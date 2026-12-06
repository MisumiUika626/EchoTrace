"""Run as .venv/bin/python -m scripts.benchmark_single_sentence {dev,fit,acceptance}."""
import argparse
import asyncio
import csv
import fcntl
import json
import math
import os
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.small_models.single_sentence import (
    GATES,
    check_overlap,
    decode,
    grade,
    rank_baselines,
    read_cases,
    top_confusions,
    validate_evaluation_sets,
)
from scripts.single_sentence_models import PILOT, ROOT, digest, fit_head, load_predictor, read

DATA = ROOT / "tests/fixtures/short_corpus/single_sentence_v1"
DEFAULT_OUTPUT = PILOT.parent / "2026-12-05-single-sentence-v1"
WARMUP = "午饭吃了一碗面。"


def atomic_write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def save(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def pin(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"frozen artifact differs: {path.name}")
    else:
        save(path, value)


def old_rows():
    return [{"id": r["id"], "group": r["family"], "text": r["messages"][-1]["text"]}
            for r in read(PILOT / "train.json")]


def contract(out):
    fixture_lock = read(DATA / "protocol.json")
    if fixture_lock["gates"] != GATES:
        raise ValueError("scoring thresholds changed")
    for filename, sha in fixture_lock["fixtures"].items():
        if digest(DATA / filename) != sha:
            raise ValueError(f"frozen dataset changed: {filename}")
    dev, acceptance = [read_cases(DATA / f"{s}.tsv") for s in ("dev", "acceptance")]
    validate_evaluation_sets(dev, acceptance)
    previous = old_rows()
    for cases in (dev, acceptance):
        check_overlap(cases, previous)
    files = [PILOT / n for n in ("C1-model.json", "model-download.json", "adapter-manifest.json",
                                  "input-protocol.json", "user-settings.json", "train.json")]
    files += [ROOT / p for p in ("scripts/benchmark_single_sentence.py", "scripts/single_sentence_models.py",
                                 "scripts/run_lora_pilot.py", "scripts/run_lora_c1.py",
                                 "experiments/small_models/lora_pilot.py", "experiments/small_models/public_experiment.py",
                                 "echotrace/router/q1_protocol.py",
                                 "experiments/small_models/single_sentence.py", "echotrace/router/ollama.py",
                                 "scripts/benchmark_reply_router.py", "scripts/diagnose_social_bottlenecks.py")]
    pin(out / "run-lock.json", {"protocol": fixture_lock, "sha256": {
        str(p.relative_to(ROOT)): digest(p) for p in files}, "warmup": WARMUP,
        "packages": {p: version(p) for p in ("numpy", "scikit-learn", "torch", "peft", "transformers")}})
    return dev, acceptance


def completed(path, rows):
    if not path.exists():
        return []
    items = [json.loads(line) for line in path.read_text().splitlines()]
    if len(items) > len(rows) or any(any(item[k] != case[k] for k in case)
                                      for item, case in zip(items, rows)):
        raise ValueError(f"prediction IDs or cases changed: {path.name}")
    expected_model = path.stem.rsplit("-", 1)[-1]
    for item in items:
        decoded = decode(item["raw"], item.get("truncated", False))
        if (item["model"] != expected_model
                or decoded != (item["predicted"], item["error"])
                or not math.isfinite(item["ms"]) or item["ms"] < 0):
            raise ValueError(f"inconsistent prediction: {path.name}")
    return items


async def evaluate(name, split, rows, out, base_path):
    path = out / f"{split}-{name}.jsonl"
    results = completed(path, rows)
    if len(results) == len(rows):
        return results
    predictor = await load_predictor(name, out, base_path)
    await predictor(WARMUP)
    for case in rows[len(results):]:
        start = perf_counter()
        result = await predictor(case["text"])
        predicted, error = decode(result["raw"], result.get("truncated", False))
        ms = (perf_counter() - start) * 1000
        results.append({**case, "model": name, **result, "predicted": predicted, "error": error, "ms": ms})
        atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
        if len(results) % 10 == 0:
            print(f"{split} {name}: {len(results)}/{len(rows)}", flush=True)
    return results


def valid_training(rows, targets, dev, acceptance):
    base = [r for r in rows if r["kind"] == "base"]
    contrasts = [r for r in rows if r["kind"] == "contrast"]
    if (len(rows) != 128 or len({r["id"] for r in rows}) != 128 or len(contrasts) != 32
            or Counter(r["label"] for r in base) != dict.fromkeys(range(8), 12)):
        raise ValueError("training requires 96 balanced base rows and 32 contrasts")
    old = {r["id"]: r for r in read(PILOT / "train.json")}
    for r in base:
        if r["source"] != "new":
            prior = old[r["source"]]
            if prior["messages"][-1]["text"] != r["text"] or prior["family"] != r["group"]:
                raise ValueError("incorrect training provenance")
    pairs = defaultdict(list)
    for r in contrasts:
        pairs[r["group"]].append(r["label"])
    desired = Counter(tuple(sorted(pair)) for pair in targets for _ in range(8))
    if Counter(tuple(sorted(labels)) for labels in pairs.values()) != desired:
        raise ValueError("contrast labels do not match the two development confusions")
    for cases in (dev, acceptance):
        check_overlap(rows, cases)
    check_overlap(rows)
    check_overlap([r for r in rows if r["source"] == "new"], old_rows())


def paired_differences(preds):
    differences = {}
    for i, (a, first) in enumerate(preds.items()):
        for b, second in list(preds.items())[i + 1:]:
            fixed, lost = [], []
            for x, y in zip(first, second, strict=True):
                if x["id"] != y["id"]:
                    raise ValueError("comparison ID mismatch")
                was, now = x["predicted"] == x["label"], y["predicted"] == y["label"]
                if now and not was:
                    fixed.append(x["id"])
                if was and not now:
                    lost.append(x["id"])
            differences[f"{b}_vs_{a}"] = {"fixed": fixed, "new_errors": lost}
    return differences


def summarize(split, preds, out):
    scores = {name: grade(rows, split) for name, rows in preds.items()}
    save(out / f"{split}-metrics.json", {"models": scores, "comparisons": paired_differences(preds)})
    with (out / f"{split}-errors.tsv").open("w", encoding="utf-8", newline="") as stream:
        cols = ["id", "model", "text", "label", "predicted", "raw", "error", "reason"]
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for rows in preds.values():
            writer.writerows(r for r in rows if r["label"] != r["predicted"])
    return scores


async def run(stage, out, base_path):
    dev, acceptance = contract(out)
    if stage != "dev" and not (out / "baseline-decision.json").exists():
        raise ValueError("run the development baselines first")
    baselines = {}
    for name in ("C1", "Q1"):
        path = out / f"dev-{name}.jsonl"
        if stage != "dev" and len(completed(path, dev)) != len(dev):
            raise ValueError("missing frozen baseline predictions")
        baselines[name] = await evaluate(name, "dev", dev, out, base_path)
    scores = {k: grade(v, "dev") for k, v in baselines.items()}
    best = rank_baselines(scores)
    passed = scores[best]["passed"]
    targets = top_confusions(baselines.values())
    pin(out / "baseline-decision.json", {
        "best": best, "passed": passed, "top_confusions": [list(p) for p in targets],
        "predictions": {k: digest(out / f"dev-{k}.jsonl") for k in baselines}})
    preds = dict(baselines)
    selected = best if passed else None
    if stage == "fit" and passed:
        raise ValueError("a baseline passed; proceed directly to acceptance")
    if stage == "fit" or (out / "C2-model.json").exists():
        rows = read_cases(DATA / "train.tsv")
        valid_training(rows, targets, dev, acceptance)
        pin(out / "fit-lock.json", {"train_sha256": digest(DATA / "train.tsv"), "targets": [list(p) for p in targets],
                                    "seed": 11, "weighted": True, "input": "raw incoming text"})
        if not (out / "C2-model.json").exists():
            save(out / "C2-model.json", await fit_head(rows))
        pin(out / "head-lock.json", {"sha256": digest(out / "C2-model.json")})
        if stage == "acceptance" and not (out / "selection.json").exists():
            raise ValueError("complete the C2 development evaluation first")
        preds["C2"] = await evaluate("C2", "dev", dev, out, base_path)
        if grade(preds["C2"], "dev")["passed"]:
            selected = "C2"

    scores = summarize("dev", preds, out)
    if selected or "C2" in preds:
        pin(out / "selection.json", {"selected": selected, "best_baseline": best,
            "run_lock_sha256": digest(out / "run-lock.json"),
            "dev_predictions": {k: digest(out / f"dev-{k}.jsonl") for k in preds},
            "C2_sha256": digest(out / "C2-model.json") if "C2" in preds else None})
    if stage == "acceptance":
        if selected is None:
            raise ValueError("development gate failed; acceptance set reserved")
        models = list(dict.fromkeys(["C1", "Q1", selected]))
        pin(out / "acceptance-lock.json", {"selection_sha256": digest(out / "selection.json"),
                                           "models": models, "cases_sha256": digest(DATA / "acceptance.tsv")})
        results = {name: await evaluate(name, stage, acceptance, out, base_path) for name in models}
        scores = summarize(stage, results, out)
        s, b = scores[selected], scores[best]
        improved = selected == "C2" and s["passed"] and s["correct"] > b["correct"] and s["request_chat"] <= b["request_chat"]
        pin(out / "verdict.json", {"selected": selected, "passed": s["passed"], "improved": improved,
                                   "predictions": {k: digest(out / f"acceptance-{k}.jsonl") for k in results}})
    print({k: (s["correct"], s["n"], s["passed"]) for k, s in scores.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "fit", "acceptance"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--qwen-base", type=Path, help="local copy matching the pilot's SHA-256 manifest")
    args = parser.parse_args()
    out = args.output.resolve()
    if out != DEFAULT_OUTPUT and out.exists() and any(out.iterdir()) and not (out / "run-lock.json").exists():
        parser.error("use a new output directory or resume an existing single-sentence run")
    out.mkdir(parents=True, exist_ok=True)
    # Lock the directory itself, without creating a stale lock file on interruption.
    fd = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args.stage, out, args.qwen_base))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
