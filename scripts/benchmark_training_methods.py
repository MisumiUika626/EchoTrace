"""Offline sequential training-method comparison. Run from the repository root."""

import asyncio
import json
import random
from itertools import combinations
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from experiments.small_models.public_experiment import fit_linear
from experiments.small_models.single_sentence import grade, read_cases
from scripts.benchmark_single_sentence import atomic_write, completed, pin, save
from scripts.single_sentence_models import PILOT, ROOT, Encoder, digest, read, unit

OUT = ROOT / "docs/verification/short-corpus/2026-12-05-training-methods"
V1 = OUT.parent / "2026-12-05-single-sentence-v1"
DATA = ROOT / "tests/fixtures/short_corpus/single_sentence_v1"


def grouped_folds(rows, originals):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    keys = []
    for row in rows:
        group = "event:" + row["group"]
        source = originals.get(row["source"])
        if source:
            dialogue = "dialogue:" + source["source"] + ":" + str(source["original_dialogue_id"])
            parent[find(dialogue)] = find(group)
        keys.append(group)
    groups = [find(k) for k in keys]
    y = np.array([r["label"] for r in rows])
    folds = np.full(len(rows), -1)
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=11)
    for fold, (train, held) in enumerate(splitter.split(np.zeros((len(rows), 1)), y, groups)):
        if set(y[train]) != set(range(8)) or set(np.array(groups)[train]) & set(np.array(groups)[held]):
            raise ValueError("invalid grouped training fold")
        if np.any(folds[held] != -1):
            raise ValueError("duplicate held-out assignment")
        folds[held] = fold
    if np.any(folds == -1):
        raise ValueError("missing held-out assignment")
    return [{"id": r["id"], "fold": int(folds[i]), "group": groups[i], "label": r["label"]} for i, r in enumerate(rows)]


def contrast_pairs(rows):
    rng = random.Random(11)
    positives = []
    used = set()

    def add(a, b, target):
        key = tuple(sorted((a["id"], b["id"])))
        if a["id"] == b["id"] or key in used:
            return False
        used.add(key)
        return {
            "left": a["id"],
            "right": b["id"],
            "left_label": a["label"],
            "right_label": b["label"],
            "target": target,
        }

    for code in range(8):
        candidates = list(combinations([r for r in rows if r["label"] == code], 2))
        rng.shuffle(candidates)
        candidates.sort(key=lambda pair: pair[0]["group"] == pair[1]["group"])
        for a, b in candidates[:16]:
            positives.append(add(a, b, 1))
    negatives = []
    replacements = [r for r in rows if r["kind"] == "replacement" and r["label"] != 2]
    for a, b in combinations(replacements, 2):
        if a["group"] == b["group"]:
            negatives.append(add(a, b, 0))
    if len(negatives) != 8:
        raise ValueError("missing eight C3 hard pairs")
    candidates = [(a, b) for a, b in combinations(rows, 2) if a["label"] != b["label"]]
    rng.shuffle(candidates)
    priority = {frozenset(p) for p in ((5, 0), (5, 4), (5, 6), (5, 7), (2, 0))}
    candidates.sort(key=lambda pair: frozenset((pair[0]["label"], pair[1]["label"])) not in priority)
    # Cycle the priority confusion categories before filling from other classes.
    for pair in sorted(priority, key=lambda x: sorted(x)):
        for a, b in [p for p in candidates if frozenset((p[0]["label"], p[1]["label"])) == pair][:20]:
            value = add(a, b, 0)
            if value:
                negatives.append(value)
    for a, b in candidates:
        if len(negatives) == 128:
            break
        value = add(a, b, 0)
        if value:
            negatives.append(value)
    assert len(positives) == len(negatives) == 128 and all(positives + negatives)
    return positives + negatives


def fit(vectors, rows, C):
    with threadpool_limits(limits=1):
        model, info = fit_linear(vectors, [[r["label"]] for r in rows], seed=11, weighted=True, C=C)
    if not info["converged"]:
        raise ValueError("classifier did not converge")
    return {
        "classes": model.classes_.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "fit": info,
        "C": C,
    }


def classify(artifact, vector):
    scores = np.asarray(artifact["coef"]) @ vector + artifact["intercept"]
    code = int(artifact["classes"][int(np.argmax(scores))])
    return {"raw": str(code), "predicted": code, "error": None, "scores": scores.tolist()}


async def encode_once(rows, path, encoder):
    if path.exists():
        return np.load(path)
    vectors = []
    for start in range(0, len(rows), 8):
        vectors.extend(await encoder([r["text"] for r in rows[start : start + 8]]))
    result = np.asarray(vectors)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.save(f, result)
    temp.replace(path)
    return result


async def evaluate(name, rows, encoder, artifact, split="dev"):
    path = OUT / f"{split}-{name}.jsonl"
    result = completed(path, rows)
    if len(result) == len(rows):
        return result
    await encoder(["午饭吃了一碗面。"])
    for row in rows[len(result) :]:
        start = perf_counter()
        (vector,) = await encoder([row["text"]])
        pred = classify(artifact, vector)
        result.append({**row, "model": name, **pred, "ms": (perf_counter() - start) * 1000})
        atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result))
    return result


def freeze(rows):
    originals = {r["id"]: r for r in read(PILOT / "train.json")}
    folds = grouped_folds(rows, originals)
    pin(OUT / "folds.json", folds)
    pin(OUT / "pairs.json", contrast_pairs(rows))
    files = [
        OUT / "train.tsv",
        OUT / "replacements.json",
        DATA / "dev.tsv",
        DATA / "acceptance.tsv",
        V1 / "dev-C2.jsonl",
        V1 / "C2-model.json",
    ]
    files += [
        ROOT / p
        for p in (
            "scripts/benchmark_training_methods.py",
            "experiments/small_models/public_experiment.py",
            "experiments/small_models/single_sentence.py",
            "echotrace/router/q1_protocol.py",
        )
    ]
    pin(
        OUT / "protocol.json",
        {
            "files": {str(p.relative_to(ROOT)): digest(p) for p in files},
            "gates": read(DATA / "protocol.json")["gates"],
            "human_reviewed": 0,
            "seed": 11,
            "heads": {
                "C": [0.1, 1, 10],
                "solver": "lbfgs",
                "tol": 1e-6,
                "max_iter": 2000,
                "normalization": "L2",
                "weighted": True,
                "cv": "4-fold StratifiedGroupKFold; union event and original dialogue",
                "cv_order": ["8-class macro F1 descending", "request-chat ascending", "C=1,.1,10"],
            },
            "candidate_order": ["passed only", "correct descending", "request-chat ascending", "warmed p50 ascending"],
            "comparisons": [["C2", "C3"], ["C3", "Tuned"], ["Tuned", "BGE"], ["BGE", "BGEFT"]],
            "bge": {
                "repo": "BAAI/bge-small-zh-v1.5",
                "revision": "resolve and hash before BGE inference",
                "pool": "CLS",
                "max_length": 512,
                "device": "cpu",
                "dtype": "float32",
                "threads": 4,
                "prefix": "",
                "loss": "MSE of cosine similarity",
                "lr": 2e-5,
                "batch": 16,
                "epochs": 2,
                "positive_pairs": 128,
                "negative_pairs": 128,
                "selection": "last epoch",
            },
            "acceptance": ["selected", "direct comparator", "C1", "Q1", "C2"],
            "old_comparator": "Q1",
        },
    )
    return np.array([r["fold"] for r in folds])


async def heads(rows, dev, folds):
    client = await Encoder.verified()

    async def encode(texts):
        return [unit(v) for v in await client.embed(texts)]

    x = await encode_once(rows, OUT / "existing-train-vectors.npy", encode)
    cv = {}
    y = np.array([r["label"] for r in rows])
    for C in (0.1, 1, 10):
        pred = np.full(len(rows), -1)
        for fold in range(4):
            train = np.where(folds != fold)[0]
            held = np.where(folds == fold)[0]
            artifact = fit(x[train], [rows[i] for i in train], C)
            for i in held:
                pred[i] = classify(artifact, x[i])["predicted"]
        cv[str(C)] = {
            "C": C,
            "macro_f1": float(f1_score(y, pred, labels=list(range(8)), average="macro", zero_division=0)),
            "request_chat": int(sum(a in (5, 7) and b < 5 for a, b in zip(y, pred))),
            "predictions": [
                {"id": r["id"], "fold": int(folds[i]), "label": r["label"], "predicted": int(pred[i])}
                for i, r in enumerate(rows)
            ],
        }
    order = {1: 0, 0.1: 1, 10: 2}
    selected = min(cv.values(), key=lambda s: (-s["macro_f1"], s["request_chat"], order[s["C"]]))["C"]
    pin(OUT / "cv.json", {"results": cv, "selected_C": selected})
    names = {"C3": 1}
    if selected != 1:
        names["Tuned"] = selected
    for name, C in names.items():
        path = OUT / f"{name}-model.json"
        if not path.exists():
            artifact = fit(x, rows, C)
            artifact.update(
                encoder="existing", embedding_digest=read(PILOT / "C1-model.json")["models"]["qwen3-embedding:0.6b"]
            )
            save(path, artifact)
        await evaluate(name, dev, encode, read(path))
    return selected, "C3" if selected == 1 else "Tuned"


def results(dev):
    return {p.stem[4:]: grade(completed(p, dev), "dev") for p in OUT.glob("dev-*.jsonl")}


async def run():
    rows = read_cases(OUT / "train.tsv")
    dev = read_cases(DATA / "dev.tsv")
    folds = freeze(rows)
    C, tuned = await heads(rows, dev, folds)
    save(OUT / "development.json", results(dev))
    scores = results(dev)
    passed = [n for n in scores if scores[n]["passed"]]
    save(OUT / "progress.json", {"C": C, "tuned": tuned, "head_passed": passed})
    print({n: (s["correct"], s["hits"], s["passed"]) for n, s in scores.items()}, flush=True)


if __name__ == "__main__":
    asyncio.run(run())
