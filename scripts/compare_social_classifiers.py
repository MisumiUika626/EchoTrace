"""A/B/C comparison on declared, seen development groups; never final evaluation."""

import argparse
import asyncio
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_models.frozen_head import FrozenHead
from experiments.small_models.intent import _unit
from scripts.benchmark_reply_router import REPO, digest, model_identity, read_json, write_json
from scripts.diagnose_short_corpus import latency_summary
from scripts.diagnose_social_bottlenecks import AuditClient, parse_code, request

LABELS = {
    0: "其他/不确定/需要这几类之外的回应",
    1: "回应感谢",
    2: "回应告别",
    3: "积极认可或回应有趣见闻",
    4: "轻度共情或接吐槽",
}


def canonical(row):
    return (
        "\n".join(("本人：" if m["role"] == "me" else "对方：") + m["text"] for m in row["messages"])
        + "\n本人未发送草稿："
        + row["draft"]
    )


def nn_prob(vector, references, training):
    scores = [sum(a * b for a, b in zip(vector, ref)) for ref in references]
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    allowed = training[best]["allowed"]
    return [1 / len(allowed) if label in allowed else 0.0 for label in range(5)], best, scores[best]


def metrics(records, method):
    rr = [r for r in records if r["method"] == method]
    matrix = {str(i): {str(j): 0 for j in [0, 1, 2, 3, 4, "parse_error"]} for i in range(5)}
    for r in rr:
        if len(r["allowed"]) == 1:
            matrix[str(r["allowed"][0])][str(r["prediction"]) if r["prediction"] is not None else "parse_error"] += 1
    recalls = {
        str(i): {
            "correct": matrix[str(i)][str(i)],
            "total": sum(matrix[str(i)].values()),
            "recall": matrix[str(i)][str(i)] / sum(matrix[str(i)].values()) if sum(matrix[str(i)].values()) else None,
        }
        for i in range(5)
    }
    return {
        "n": len(rr),
        "allowed_set_correct": sum(r["prediction"] in r["allowed"] for r in rr),
        "confusion_single_label_only": matrix,
        "per_class_single_label_recall": recalls,
        "output_distribution": {str(i): sum(r["prediction"] == i for r in rr) for i in range(5)},
        "parse_errors": sum(r["prediction"] is None for r in rr),
        "uncertain_or_other": sum(r["prediction"] == 0 for r in rr),
        "latency_ms": latency_summary([r["end_to_end_ms"] for r in rr]),
        "classifier_only_ms": latency_summary([r["classifier_ms"] for r in rr]),
        "human_quality": "pending; labels are AI development judgments",
    }


async def run(output):
    data = read_json(output / "data.json")
    training = [r for r in data if r["split"] == "train"]
    validation = [r for r in data if r["split"] == "validation"]
    assert not {r["family"] for r in training} & {r["family"] for r in validation}
    if (output / "results.jsonl").exists():
        raise ValueError("refuse to overwrite results")
    models = await model_identity()
    write_json(
        output / "config.json",
        {
            "kind": "T2_seen_development_group_comparison_not_calibration",
            "labels": LABELS,
            "data_sha256": digest(output / "data.json"),
            "models": models,
            "head": {"epochs": 80, "rate": 0.2, "l2": 0.001, "backbone_frozen": True},
            "B": "cosine nearest1 example, no tuned threshold",
            "A": "short prompt, scalar code schema, no extra output fields",
            "calibration": "paused",
            "final_test": "not_opened",
            "production": False,
            "sources": {
                s: digest(REPO / s)
                for s in [
                    "scripts/compare_social_classifiers.py",
                    "experiments/small_models/frozen_head.py",
                    "scripts/diagnose_social_bottlenecks.py",
                    "experiments/small_models/short_corpus.py",
                ]
            },
        },
    )
    client = AuditClient()
    cache = {}
    cache_path = output / "input-vector-cache.json"
    if cache_path.exists():
        stored = read_json(cache_path)
        if stored["models"] != models:
            raise ValueError("model cache mismatch")
        cache = stored["vectors"]

    def key(text):
        return hashlib.sha256(text.encode()).hexdigest()

    async def encode(texts):
        missing = list(dict.fromkeys(t for t in texts if key(t) not in cache))
        for start in range(0, len(missing), 8):
            batch = missing[start : start + 8]
            vectors = await client.embed(batch)
            if len(vectors) != len(batch):
                raise ValueError("embedding count mismatch")
            for text, v in zip(batch, vectors):
                cache[key(text)] = _unit(v)
            write_json(cache_path, {"models": models, "vectors": cache})
        return [cache[key(t)] for t in texts]

    started = perf_counter()
    references = await encode([canonical(r) for r in training])
    reference_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    head = FrozenHead(5).fit(references, [set(r["allowed"]) for r in training])
    train_ms = (perf_counter() - started) * 1000
    write_json(
        output / "head.json",
        {
            "weights": head.weights,
            "bias": head.bias,
            "training_data_sha256": digest(output / "data.json"),
            "backbone_models": models,
        },
    )
    system = "判断该怎样接话，只输出编号：0其他/不确定，1回应感谢，2回应告别，3积极认可/回应有趣见闻，4轻度共情/接吐槽。问号、知识和负面情绪不自动需要深入。明确交付不能只附和。0不代表必须深入回答。"
    records = []
    with (output / "results.jsonl").open("w") as stream:
        for row in validation:
            start = perf_counter()
            trace_start = len(client.trace)
            body = request(system, canonical(row), budget=32, grammar={"type": "integer", "enum": [0, 1, 2, 3, 4]})
            response = await client._post("/api/chat", body)
            parsed = parse_code(response, set(range(5)))
            ms = (perf_counter() - start) * 1000
            record = {
                "method": "A",
                "id": row["id"],
                "family": row["family"],
                "allowed": row["allowed"],
                "prediction": parsed["code"],
                "parse_error": parsed["error"],
                "classifier_ms": ms,
                "embedding_ms": 0.0,
                "end_to_end_ms": ms,
                "raw": response,
                "input": canonical(row),
                "trace": client.trace[trace_start:],
            }
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print("A", row["id"], parsed["code"], "allowed", row["allowed"], flush=True)
        for row in validation:
            text = canonical(row)
            hit = key(text) in cache
            started = perf_counter()
            vector = (await encode([text]))[0]
            embedding_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            prob, best, similarity = nn_prob(vector, references, training)
            b_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            cp = head.predict_proba(vector)
            c_ms = (perf_counter() - started) * 1000
            for method, probabilities, classifier_ms in [("B", prob, b_ms), ("C", cp, c_ms)]:
                prediction = max(range(5), key=lambda i: (probabilities[i], -i))
                record = {
                    "method": method,
                    "id": row["id"],
                    "family": row["family"],
                    "allowed": row["allowed"],
                    "prediction": prediction,
                    "scores": probabilities,
                    "classifier_ms": classifier_ms,
                    "embedding_ms": embedding_ms,
                    "embedding_cache_hit": hit,
                    "end_to_end_ms": embedding_ms + classifier_ms,
                    "input": text,
                    "nearest_example": training[best]["id"] if method == "B" else None,
                    "similarity": similarity if method == "B" else None,
                }
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                print(method, row["id"], prediction, "allowed", row["allowed"], flush=True)
    write_json(
        output / "summary.json",
        {
            "methods": {m: metrics(records, m) for m in ["A", "B", "C"]},
            "reference_encoding_ms": reference_ms,
            "head_training_ms": train_ms,
            "peak_client_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "rss_scope": "Python client+linear head, excludes Ollama server; not full system peak",
            "B_C_embedding_cost": "same frozen query encoding charged to each logical path; encoded only once",
            "no_threshold_tuning": True,
            "final_unseen": False,
        },
    )
    write_json(output / "requests.json", client.trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args().out))
