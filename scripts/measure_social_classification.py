"""Separate warmed matched-input B/C timing; no concurrent regression or fitting."""

import asyncio
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.benchmark_reply_router import model_identity, read_json, write_json
from scripts.compare_social_classifiers import canonical
from scripts.diagnose_short_corpus import latency_summary
from scripts.diagnose_social_bottlenecks import AuditClient
from scripts.evaluate_social_selection import ROOT, Encoder, MemorySampler
from scripts.train_social_public import projected_scores


async def run():
    out = ROOT / "classifier-performance"
    out.mkdir(exist_ok=False)
    rows = read_json(ROOT / "dataset.json")
    train = [r for r in rows if r["split"] == "train" and len(r["internal_allowed"]) == 1]
    # First10 of strict validation, fixed by order, not chosen by prediction quality.
    excluded = set(read_json(ROOT / "strict-validation-cohort.json")["excluded_validation_ids"])
    valid = [r for r in rows if r["split"] == "validation" and r["id"] not in excluded][:10]
    models = await model_identity()
    cache = read_json(ROOT / "classification/vectors.json")
    if cache["models"] != models:
        raise ValueError("classification cache identity changed")
    import hashlib

    vectors = cache["vectors"]
    x = np.array([vectors[hashlib.sha256(canonical(r).encode()).hexdigest()] for r in train])
    params = {}
    started = perf_counter()
    for name in ["C-standard-augmented", "C-balanced-augmented"]:
        m = read_json(ROOT / f"classification/{name}-seed11-model.json")
        params[name] = {
            "weights": np.array(m["coefficients"]),
            "bias": np.array(m["intercept"]),
            "classes": m["classes"],
        }
    restore_ms = (perf_counter() - started) * 1000
    client = AuditClient()
    encoder = Encoder(client, models)
    start = perf_counter()
    await encoder.encode([canonical(valid[0])], force=True, persist=False)
    warm_ms = (perf_counter() - start) * 1000
    records = []
    with MemorySampler() as memory, threadpool_limits(limits=1):
        for row in valid:
            start = perf_counter()
            v = np.array((await encoder.encode([canonical(row)], force=True, persist=False))[0])
            embedding_ms = (perf_counter() - start) * 1000
            for name in ["B-augmented", "C-standard-augmented", "C-balanced-augmented"]:
                start = perf_counter()
                if name.startswith("B"):
                    raw = x @ v
                    internal = np.full(8, -1e6)
                    for label in range(8):
                        idx = [i for i, r in enumerate(train) if r["internal_allowed"][0] == label]
                        if idx:
                            internal[label] = raw[idx].max()
                else:
                    model = params[name]
                    raw = model["weights"] @ v + model["bias"]
                    internal = np.full(8, -1e6)
                    internal[model["classes"]] = raw
                prediction = int(np.argmax(projected_scores(internal)))
                classifier_ms = (perf_counter() - start) * 1000
                records.append(
                    {
                        "id": row["id"],
                        "method": name,
                        "embedding_ms": embedding_ms,
                        "classifier_ms": classifier_ms,
                        "logical_total_ms": embedding_ms + classifier_ms,
                        "prediction": prediction,
                    }
                )
    encoder.save()  # outside the measurement window
    write_json(out / "results.json", records)
    write_json(
        out / "summary.json",
        {
            "kind": "warmed matched10 inputs, cached refs, one shared actual query encoding charged to each logical arm",
            "models": models,
            "model_restore_ms": restore_ms,
            "first_measured_embedding_warmup_ms": warm_ms,
            "first_embedding_api_metadata": {
                k: v for k, v in client.trace[0].get("response", {}).items() if k != "embeddings"
            },
            "arms": {
                name: {
                    "embedding_ms": latency_summary([r["embedding_ms"] for r in records if r["method"] == name]),
                    "classifier_ms": latency_summary([r["classifier_ms"] for r in records if r["method"] == name]),
                    "total_ms": latency_summary([r["logical_total_ms"] for r in records if r["method"] == name]),
                }
                for name in ["B-augmented", "C-standard-augmented", "C-balanced-augmented"]
            },
            "memory": memory.report(),
            "no_background_regression": True,
        },
    )


if __name__ == "__main__":
    asyncio.run(run())
