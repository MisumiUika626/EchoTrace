"""Dry-run full experimental C-standard -> top1-function pool -> retrieval Top1 timing."""

import asyncio
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.small_models.intent import prepare_context
from experiments.small_models.short_corpus import retrieval_document, retrieval_query
from scripts.benchmark_reply_router import REPO, digest, model_identity, read_json, write_json
from scripts.compare_social_classifiers import canonical
from scripts.compare_social_pools import pool_for_classes
from scripts.diagnose_short_corpus import latency_summary
from scripts.diagnose_social_bottlenecks import AuditClient
from scripts.evaluate_social_selection import ROOT, Encoder, MemorySampler
from scripts.train_social_public import projected_scores


async def run():
    out = ROOT / "end-to-end-performance"
    out.mkdir(exist_ok=False)
    excluded = set(read_json(ROOT / "strict-validation-cohort.json")["excluded_validation_ids"])
    cases = [r for r in read_json(ROOT / "dataset.json") if r["split"] == "validation" and r["id"] not in excluded][:10]
    corpus = read_json(REPO / "tests/fixtures/short_corpus/v1/corpus.json")
    model = read_json(ROOT / "classification/C-standard-augmented-seed11-model.json")
    weights = np.array(model["coefficients"])
    bias = np.array(model["intercept"])
    models = await model_identity()
    client = AuditClient()
    encoder = Encoder(client, models)
    write_json(
        out / "config.json",
        {
            "kind": "complete experimental C-standard/raw-no-rejection -> top1 class -> corpus retrieval Top1;dry-run only",
            "n": 10,
            "selection": "first10 strict validation, same as classifier performance",
            "warmup": 1,
            "selector": False,
            "Top2": False,
            "models": models,
            "head_sha256": digest(ROOT / "classification/C-standard-augmented-seed11-model.json"),
            "cache_disk_IO": "outside timed region",
            "final_test": "not_opened",
            "source": digest(Path(__file__)),
        },
    )
    start = perf_counter()
    await encoder.encode([retrieval_document(e) for e in corpus])
    setup_ms = (perf_counter() - start) * 1000
    await encoder.encode([canonical(cases[0])], force=True, persist=False)
    records = []
    with MemorySampler() as memory, threadpool_limits(limits=1):
        for row in cases:
            start = perf_counter()
            stage = perf_counter()
            v = np.array((await encoder.encode([canonical(row)], force=True, persist=False))[0])
            classification_embed_ms = (perf_counter() - stage) * 1000
            stage = perf_counter()
            internal = np.full(8, -1e6)
            internal[model["classes"]] = weights @ v + bias
            scores = projected_scores(internal)
            label = int(np.argmax(scores))
            head_ms = (perf_counter() - stage) * 1000
            view = prepare_context({"draft": row["draft"], "recent_text": ""}, row["messages"])
            entries = pool_for_classes(corpus, [label], view["target"]) if label else []
            retrieval_embed_ms = 0.0
            retrieval_ms = 0.0
            ranked = []
            if entries:
                stage = perf_counter()
                q = (await encoder.encode([retrieval_query(view)], force=True, persist=False))[0]
                retrieval_embed_ms = (perf_counter() - stage) * 1000
                stage = perf_counter()
                vv = await encoder.encode([retrieval_document(e) for e in entries], persist=False)
                ranked = [{**e, "similarity": sum(a * b for a, b in zip(q, v))} for e, v in zip(entries, vv)]
                ranked.sort(key=lambda r: (-r["similarity"], r["id"]))
                retrieval_ms = (perf_counter() - stage) * 1000
            result = {
                "id": row["id"],
                "messages": row["messages"],
                "draft": row["draft"],
                "prediction": label,
                "scores": scores,
                "route": "draft_only" if ranked else "hold",
                "text": ranked[0]["text"] if ranked else None,
                "candidates": [{"id": e["id"], "text": e["text"], "score": e["similarity"]} for e in ranked[:5]],
                "classification_embedding_ms": classification_embed_ms,
                "head_ms": head_ms,
                "retrieval_embedding_ms": retrieval_embed_ms,
                "retrieval_ms": retrieval_ms,
                "total_ms": (perf_counter() - start) * 1000,
                "delivery": "never sent, policy not accepted",
            }
            records.append(result)
            print(row["id"], label, repr(result["text"]), result["total_ms"], flush=True)
    encoder.save()
    write_json(out / "results.json", records)
    write_json(
        out / "summary.json",
        {
            "n": 10,
            "drafts": sum(r["route"] == "draft_only" for r in records),
            "holds": sum(r["route"] == "hold" for r in records),
            "total_ms": latency_summary([r["total_ms"] for r in records]),
            "document_warm_cache_setup_ms": setup_ms,
            "memory": memory.report(),
            "scope": "full experimental dry-run architecture, no Selector/free generation/actual permission grant; naturalness and task correctness pending",
        },
    )


if __name__ == "__main__":
    asyncio.run(run())
