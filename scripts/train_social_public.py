"""One fixed B/C public-development round, no A sweep or final evaluation."""

import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from experiments.small_models.public_experiment import check_group_isolation, fit_linear, rejection_decision
from scripts.benchmark_reply_router import REPO, digest, model_identity, read_json, write_json
from scripts.compare_social_classifiers import canonical
from scripts.diagnose_social_bottlenecks import AuditClient

ROOT = REPO / "docs/verification/short-corpus/2026-12-03-public-round"


def projected_scores(internal):
    return [max(internal[i] for i in (0, 5, 6, 7)), *[internal[i] for i in (1, 2, 3, 4)]]


def evaluate(rows, predictions):
    single = [(r, p) for r, p in zip(rows, predictions) if len(r["allowed"]) == 1]
    truth = [r["allowed"][0] for r, p in single]
    pred = [-1 if p is None else p for r, p in single]
    precision, recall, _, support = precision_recall_fscore_support(truth, pred, labels=list(range(5)), zero_division=0)
    accepted = [(r, p) for r, p in zip(rows, predictions) if p not in (None, 0)]
    social = [(r, p) for r, p in zip(rows, predictions) if r["social_short_sufficient"]]
    tasks = [
        (r, p)
        for r, p in zip(rows, predictions)
        if r["other_reason"] == "explicit_help"
        or str(r.get("request_evaluation_status", r.get("request_status", ""))).startswith("pending")
    ]
    ambiguity = [(r, p) for r, p in zip(rows, predictions) if len(r["allowed"]) > 1]
    return {
        "n": len(rows),
        "allowed_set_correct": sum(p in r["allowed"] for r, p in zip(rows, predictions)),
        "single_label_n": len(single),
        "macro_f1_all5": float(f1_score(truth, pred, labels=list(range(5)), average="macro", zero_division=0)),
        "confusion_labels": [0, 1, 2, 3, 4, -1],
        "confusion": confusion_matrix(truth, pred, labels=[0, 1, 2, 3, 4, -1]).tolist(),
        "per_class": {
            str(i): {"precision": float(precision[i]), "recall": float(recall[i]), "support": int(support[i])}
            for i in range(5)
        },
        "output_distribution": dict(Counter(str(p) for p in predictions)),
        "accepted": len(accepted),
        "accepted_errors": sum(p not in r["allowed"] for r, p in accepted),
        "accepted_error_rate": sum(p not in r["allowed"] for r, p in accepted) / len(accepted) if accepted else None,
        "explicit_request_n": len(tasks),
        "explicit_request_misaccepted": [r["id"] for r, p in tasks if p not in (None, 0)],
        "social_short_n": len(social),
        "social_short_rejected": [r["id"] for r, p in social if p in (None, 0)],
        "ambiguous_n": len(ambiguity),
        "ambiguous_allowed_hits": sum(p in r["allowed"] for r, p in ambiguity),
        "human_review": "pending; AI development labels, not final quality",
    }


async def run():
    out = ROOT / "classification"
    out.mkdir(exist_ok=False)
    rows = read_json(ROOT / "dataset.json")
    check_group_isolation(rows)
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "validation"]
    old = [r for r in train if r.get("old_material")]
    models = await model_identity()
    client = AuditClient()
    cache = {}
    previous = read_json(REPO / "docs/verification/short-corpus/2026-12-03-t2-classifiers-v1/input-vector-cache.json")
    if previous["models"] != models:
        raise ValueError("old embedding cache model mismatch")
    cache.update(previous["vectors"])

    def key(text):
        return hashlib.sha256(text.encode()).hexdigest()

    unique = list(dict.fromkeys(canonical(r) for r in rows))
    missing = [t for t in unique if key(t) not in cache]
    write_json(
        out / "config.json",
        {
            "models": models,
            "dataset_sha256": digest(ROOT / "dataset.json"),
            "seeds": [11, 29, 47],
            "solver": {
                "name": "sklearn.LogisticRegression",
                "solver": "lbfgs",
                "C": 1.0,
                "tol": 1e-6,
                "max_iter": 2000,
            },
            "suite": ["B-old", "B-augmented", "C-standard-old", "C-standard-augmented", "C-balanced-augmented"],
            "rejection": ["none", "margin", "margin_guard"],
            "margin": 0.15,
            "other_internal": [0, 5, 6, 7],
            "score_warning": "B cosine or C decision logits, not calibrated probabilities",
            "final_test": "sealed",
            "code": digest(Path(__file__)),
        },
    )
    for start in range(0, len(missing), 8):
        batch = missing[start : start + 8]
        vectors = await client.embed(batch)
        if len(vectors) != len(batch):
            raise ValueError("embedding count mismatch")
        for text, v in zip(batch, vectors):
            cache[key(text)] = v
        write_json(
            out / "vectors.json",
            {"models": models, "canonical_version": "same role transcript + unsent draft as old T2", "vectors": cache},
        )
        print("encoded", min(start + 8, len(missing)), "/", len(missing), flush=True)
    write_json(
        out / "embedding-requests.json",
        [
            {
                "request": t["request"],
                "ms": t["ms"],
                "response": {k: v for k, v in t.get("response", {}).items() if k != "embeddings"},
            }
            for t in client.trace
        ],
    )
    get = lambda rs: np.asarray([cache[key(canonical(r))] for r in rs], dtype=np.float64)
    vx = get(valid)
    records = []
    summaries = {}
    fits = []
    with (out / "predictions.jsonl").open("w") as stream, threadpool_limits(limits=1):
        for name, material, weighted in [
            ("B-old", old, False),
            ("B-augmented", train, False),
            ("C-standard-old", old, False),
            ("C-standard-augmented", train, False),
            ("C-balanced-augmented", train, True),
        ]:
            usable = [r for r in material if len(r["internal_allowed"]) == 1]
            x = get(usable)
            for seed in [11] if name.startswith("B") else [11, 29, 47]:
                started = perf_counter()
                internal_scores = None
                model = None
                if name.startswith("B"):
                    raw = vx @ x.T
                    internal_scores = np.full((len(valid), 8), -1e6)
                    for label in range(8):
                        indices = [i for i, r in enumerate(usable) if r["internal_allowed"][0] == label]
                        if indices:
                            internal_scores[:, label] = raw[:, indices].max(axis=1)
                    tx = get(material) @ x.T
                    train_internal = np.full((len(material), 8), -1e6)
                    for label in range(8):
                        idx = [i for i, r in enumerate(usable) if r["internal_allowed"][0] == label]
                        if idx:
                            train_internal[:, label] = tx[:, idx].max(axis=1)
                    info = {"seed": seed, "method": "nearest_example", "reference_n": len(usable)}
                else:
                    model, info = fit_linear(
                        get(material), [r["internal_allowed"] for r in material], seed=seed, weighted=weighted
                    )
                    internal_scores = np.full((len(valid), 8), -1e6)
                    train_internal = np.full((len(material), 8), -1e6)
                    internal_scores[:, model.classes_] = model.decision_function(vx)
                    train_internal[:, model.classes_] = model.decision_function(get(material))
                    write_json(
                        out / f"{name}-seed{seed}-model.json",
                        {
                            "classes": model.classes_.tolist(),
                            "coefficients": model.coef_.tolist(),
                            "intercept": model.intercept_.tolist(),
                            "fit": info,
                        },
                    )
                duration = (perf_counter() - started) * 1000
                fits.append({"name": name, **info, "fit_and_scoring_ms": duration})
                external = [projected_scores(r) for r in internal_scores]
                train_pred = [int(np.argmax(projected_scores(r))) for r in train_internal]
                group_key = f"{name}:seed{seed}"
                summaries[group_key] = {
                    "training": evaluate(material, train_pred),
                    "validation": {},
                    "by_source": {},
                    "by_other_reason": {},
                }
                for policy in ("none", "margin", "margin_guard"):
                    pred = []
                    for row, score, internal in zip(valid, external, internal_scores):
                        decision = rejection_decision(row, score, policy)
                        pred.append(decision["prediction"])
                        record = {
                            "model": name,
                            "seed": seed,
                            "policy": policy,
                            "id": row["id"],
                            "source": row["source"],
                            "other_reason": row["other_reason"],
                            "allowed": row["allowed"],
                            "scores": score,
                            "internal_scores": internal.tolist(),
                            **decision,
                        }
                        records.append(record)
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    summaries[group_key]["validation"][policy] = evaluate(valid, pred)
                    for source in sorted({r["source"] for r in valid}):
                        selected = [i for i, r in enumerate(valid) if r["source"] == source]
                        summaries[group_key]["by_source"].setdefault(policy, {})[source] = evaluate(
                            [valid[i] for i in selected], [pred[i] for i in selected]
                        )
                    for reason in sorted({r["other_reason"] for r in valid if r["other_reason"]}):
                        selected = [i for i, r in enumerate(valid) if r["other_reason"] == reason]
                        summaries[group_key]["by_other_reason"].setdefault(policy, {})[reason] = evaluate(
                            [valid[i] for i in selected], [pred[i] for i in selected]
                        )
                stream.flush()
                m = summaries[group_key]["validation"]["none"]
                print(
                    name,
                    seed,
                    "correct",
                    m["allowed_set_correct"],
                    "/",
                    m["n"],
                    "macroF1",
                    round(m["macro_f1_all5"], 3),
                    "task_errors",
                    len(m["explicit_request_misaccepted"]),
                    "converged",
                    info.get("converged"),
                    flush=True,
                )
    write_json(out / "fit-records.json", fits)
    write_json(out / "summary.json", summaries)
    import importlib.metadata

    write_json(
        out / "environment.json",
        {
            pkg: importlib.metadata.version(pkg)
            for pkg in ["scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl", "httpx", "psutil"]
        },
    )


if __name__ == "__main__":
    asyncio.run(run())
