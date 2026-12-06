"""Freeze the passing candidate and run each distinct acceptance model once."""

import asyncio
import fcntl
import json
import os
from time import perf_counter

from experiments.small_models.single_sentence import decode, grade, read_cases
from scripts.benchmark_single_sentence import atomic_write, completed, paired_differences, pin
from scripts.benchmark_training_methods import DATA, OUT, V1, evaluate, results
from scripts.single_sentence_models import ROOT, Encoder, digest, load_predictor, read, unit


def verify_protocol():
    for filename, expected in read(OUT / "protocol.json")["files"].items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f"frozen protocol input changed: {filename}")


def extra_frozen_files(models):
    dependencies = [
        ROOT / "experiments/small_models/single_sentence.py",
        ROOT / "echotrace/router/q1_protocol.py",
        ROOT / "scripts/benchmark_single_sentence.py",
        ROOT / "scripts/run_training_methods.py",
    ]
    return dependencies + [OUT / f"{name}-model.json" for name in models if name in ("C3", "Tuned")]


async def run():
    verify_protocol()
    dev = read_cases(DATA / "dev.tsv")
    scores = results(dev)
    passing = [n for n, s in scores.items() if s["passed"]]
    if not passing:
        raise ValueError("no development candidate passed")
    selected = min(passing, key=lambda n: (-scores[n]["correct"], scores[n]["request_chat"], scores[n]["p50_ms"]))
    direct = {"C3": "C2", "Tuned": "C3"}[selected]
    models = list(dict.fromkeys([selected, direct, "C1", "Q1", "C2"]))
    files = [
        OUT / f"{selected}-model.json",
        OUT / "protocol.json",
        OUT / "cv.json",
        OUT / "folds.json",
        OUT / "pairs.json",
        OUT / "existing-train-vectors.npy",
        OUT / "development.json",
        DATA / "acceptance.tsv",
        ROOT / "scripts/accept_training_methods.py",
        ROOT / "scripts/single_sentence_models.py",
        ROOT / "scripts/benchmark_training_methods.py",
        ROOT / "scripts/run_lora_pilot.py",
        V1 / "C2-model.json",
        ROOT / "experiments/small_models/public_experiment.py",
        ROOT / "experiments/small_models/lora_pilot.py",
    ]
    files += extra_frozen_files(models)
    from scripts.single_sentence_models import PILOT

    files += [
        PILOT / p
        for p in (
            "C1-model.json",
            "adapter-manifest.json",
            "model-download.json",
            "input-protocol.json",
            "user-settings.json",
        )
    ]
    pin(
        OUT / "acceptance-lock.json",
        {
            "selected": selected,
            "direct": direct,
            "models": models,
            "fingerprints": {str(p.relative_to(ROOT)): digest(p) for p in files},
            "old_comparator": "Q1",
            "explanation": "入选仅按开发达标候选排序，验收不换候选；C3的直接对照为C2。",
        },
    )
    cases = read_cases(DATA / "acceptance.tsv")
    predictions = {}
    for name in models:
        if name in ("C3", "Tuned"):
            client = await Encoder.verified()

            async def encode(texts, client=client):
                return [unit(v) for v in await client.embed(texts)]

            predictions[name] = await evaluate(name, cases, encode, read(OUT / f"{name}-model.json"), "acceptance")
        else:
            path = OUT / f"acceptance-{name}.jsonl"
            rows = completed(path, cases)
            if len(rows) < len(cases):
                predictor = await load_predictor(name, V1, None)
                await predictor("午饭吃了一碗面。")
                for case in cases[len(rows) :]:
                    start = perf_counter()
                    pred = await predictor(case["text"])
                    code, error = decode(pred["raw"], pred.get("truncated", False))
                    rows.append(
                        {
                            **case,
                            "model": name,
                            **pred,
                            "predicted": code,
                            "error": error,
                            "ms": (perf_counter() - start) * 1000,
                        }
                    )
                    atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                    if len(rows) % 20 == 0:
                        print(name, len(rows), flush=True)
                del predictor
            predictions[name] = rows
        print(name, "finished", flush=True)
    scores = {n: grade(v, "acceptance") for n, v in predictions.items()}
    selected_score, old = scores[selected], scores["Q1"]
    report = {
        "models": scores,
        "comparisons": paired_differences(predictions),
        "selected": selected,
        "direct": direct,
        "absolute_passed": selected_score["passed"],
        "more_than_Q1": selected_score["correct"] > old["correct"],
        "request_chat_not_increased": selected_score["request_chat"] <= old["request_chat"],
    }
    report["improved_over_Q1"] = report["more_than_Q1"] and report["request_chat_not_increased"]
    pin(OUT / "acceptance-results.json", report)
    print({n: (s["correct"], s["hits"], s["passed"]) for n, s in scores.items()}, flush=True)


if __name__ == "__main__":
    fd = os.open(OUT, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run())
    finally:
        os.close(fd)
