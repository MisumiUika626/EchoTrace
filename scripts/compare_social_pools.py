"""Exploratory T3/T4 controls using saved C scores; no tuning or delivery."""

import argparse
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_models.intent import _unit, prepare_context
from experiments.small_models.response_need import concrete_request
from experiments.small_models.short_corpus import BoundedSelector, eligible_entries, retrieval_document, retrieval_query
from experiments.small_models.social_permission import check_permission
from scripts.benchmark_reply_router import REPO, digest, model_identity, read_json, write_json
from scripts.diagnose_social_bottlenecks import AuditClient

FUNCTION_ACTS = {
    1: [("respond_thanks", "thank")],
    2: [("close", "closing")],
    3: [
        ("praise", "positive_share"),
        ("joy", "positive_share"),
        ("interest", "observation"),
        ("surprise", "unexpected"),
        ("celebrate", "achievement"),
    ],
    4: [("empathy", "frustration"), ("empathy", "fatigue")],
}


def pool_for_classes(corpus, classes, text):
    result = {}
    for label in classes:
        for function, act in FUNCTION_ACTS.get(label, []):
            decision = {"intent": "casual", "function": function, "partner_act": act, "response_need": "acknowledge"}
            for row in eligible_entries(corpus, decision):
                c = row["constraints"]
                if c.get("requires_partner_thanks") and not re.search("谢谢|感谢|谢啦|谢了", text):
                    continue
                if c.get("requires_current_closing") and not re.search(
                    "回头|再聊|再见|下线|下次聊|先这样|之后聊", text
                ):
                    continue
                if c.get("requires_explicit_achievement") and not re.search("写完|做完|完成|通过|成功|搞定", text):
                    continue
                if c.get("requires_explicit_fatigue") and not re.search("累|疲惫|辛苦", text):
                    continue
                result[row["id"]] = row
    return list(result.values())


async def run(output):
    source = REPO / "docs/verification/short-corpus/2026-12-03-t2-classifiers-v1"
    rows = [r for r in read_json(source / "data.json") if r["split"] == "validation"]
    saved = {
        r["id"]: r for r in map(json.loads, (source / "results.jsonl").read_text().splitlines()) if r["method"] == "C"
    }
    corpus_path = REPO / "tests/fixtures/short_corpus/v1/corpus.json"
    corpus = read_json(corpus_path)
    cache_source = REPO / "docs/verification/short-corpus/2026-12-03-t1-given-function-v1"
    models = await model_identity()
    if read_json(cache_source / "example-vector-cache.json")["models"] != models:
        raise ValueError("reused embedding model digest changed")
    if read_json(cache_source / "config.json")["corpus"] != digest(corpus_path):
        raise ValueError("reused corpus document cache changed")
    allowed = {
        r["id"]: set(r["acceptable_ids_development_AI"])
        for r in __import__("scripts.diagnose_social_bottlenecks", fromlist=["t1_cases"]).t1_cases()
    }
    allowed["dev-016"] = {f"short-interest-{i:02}" for i in range(1, 10)}
    output.mkdir(parents=True, exist_ok=False)
    client = AuditClient()
    vectors = {}

    def key(text):
        return hashlib.sha256(text.encode()).hexdigest()

    # Only exactly identical documents/queries reuse vectors, never mix T2 canonical query with retrieval JSON.
    for r in map(
        json.loads,
        (REPO / "docs/verification/short-corpus/2026-12-03-t1-given-function-v1/results.jsonl")
        .read_text()
        .splitlines(),
    ):
        for t in r["trace"]:
            if t["path"] == "/api/embed" and "response" in t:
                for text, v in zip(t["request"]["input"], t["response"]["embeddings"]):
                    vectors[key(text)] = _unit(v)

    async def encode(texts):
        missing = list(dict.fromkeys(t for t in texts if key(t) not in vectors))
        for start in range(0, len(missing), 8):
            batch = missing[start : start + 8]
            for text, v in zip(batch, await client.embed(batch)):
                vectors[key(text)] = _unit(v)
        return [vectors[key(t)] for t in texts]

    write_json(
        output / "config.json",
        {
            "kind": "T3 exploratory top1/top2, not calibrated candidate count",
            "classification_scores": digest(source / "results.jsonl"),
            "models": models,
            "corpus_sha256": digest(corpus_path),
            "reused_T1_results_sha256": digest(cache_source / "results.jsonl"),
            "timing_scope": "arm work only; query embedding excluded; top1 can warm top2 cache",
            "source": digest(Path(__file__)),
            "authority": {"social": True, "light_opinion": True, "task_acceptance": False, "personal_decision": False},
            "note": "pool/selection are dry-run diagnostics even if insufficient; no automatic send; no proposal promotion",
        },
    )
    records = []
    with (output / "results.jsonl").open("w") as stream:
        for row in rows:
            scores = saved[row["id"]]["scores"]
            ranked = sorted(range(5), key=lambda i: (-scores[i], i))
            view = prepare_context({"draft": row["draft"], "recent_text": ""}, row["messages"])
            text = view["target"]
            truth = allowed.get(row["id"])
            query = (await encode([retrieval_query(view)]))[0]
            for count in (1, 2):
                started = perf_counter()
                trace_start = len(client.trace)
                candidates = pool_for_classes(corpus, ranked[:count], text)
                vv = await encode([retrieval_document(c) for c in candidates])
                scored = [{**c, "similarity": sum(a * b for a, b in zip(query, v))} for c, v in zip(candidates, vv)]
                scored.sort(key=lambda c: (-c["similarity"], c["id"]))
                top = scored[:5]
                record = {
                    "id": row["id"],
                    "arm": f"top{count}_classes",
                    "classes": ranked[:count],
                    "eligible_ids": [c["id"] for c in candidates],
                    "candidate_ids": [c["id"] for c in top],
                    "AI_acceptable_ids": sorted(truth) if truth is not None else None,
                    "allowed_survives_filter": bool(truth & {c["id"] for c in candidates})
                    if truth is not None
                    else None,
                    "allowed_recalled": bool(truth & {c["id"] for c in top}) if truth is not None else None,
                    "explicit_help_observed": concrete_request(text),
                    "delivery": "none",
                }
                try:
                    choice = await BoundedSelector(client).choose(view, top) if top else 0
                    chosen = top[choice - 1] if choice else None
                    record.update(
                        choice=choice,
                        text=chosen["text"] if chosen else None,
                        selected_id=chosen["id"] if chosen else None,
                        allowed_selected=bool(chosen and chosen["id"] in truth) if truth is not None else None,
                    )
                except Exception as exc:  # noqa: BLE001 - preserve diagnostics
                    record["error"] = {"type": type(exc).__name__, "message": str(exc)}
                record["trace"] = client.trace[trace_start:]
                record["ms"] = (perf_counter() - started) * 1000
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(record)
                print(
                    row["id"],
                    count,
                    "pool",
                    len(candidates),
                    "recall",
                    record["allowed_recalled"],
                    "selected",
                    repr(record.get("text")),
                    flush=True,
                )
    write_json(output / "vector-cache.json", vectors)
    settings = {"social": True, "light_opinion": True, "task_acceptance": False, "personal_decision": False}
    old = REPO / "docs/verification/short-corpus/2026-12-03-dev-diagnostic-v3/results.jsonl"
    policy = []
    for r in map(json.loads, old.read_text().splitlines()):
        origin = "free_generation" if r.get("final_source") == "local_fallback_draft" else "ai_draft"
        policy.append(
            {
                "id": r["review_id"],
                "origin": origin,
                "original_draft": r.get("final_draft"),
                "decision": check_permission(settings, "social", origin=origin),
            }
        )
    write_json(
        output / "permission-replay.json",
        {
            "kind": "T4 provenance boundary replay, not semantic permission-classifier validation",
            "settings": settings,
            "results": policy,
        },
    )
    summary = {}
    for count in (1, 2):
        rr = [r for r in records if r["arm"] == f"top{count}_classes"]
        known = [r for r in rr if r["AI_acceptable_ids"] is not None]
        summary[f"top{count}"] = {
            "cases": len(rr),
            "known_AI_candidate_cases": len(known),
            "filter_survival": sum(r["allowed_survives_filter"] for r in known),
            "recalled": sum(r["allowed_recalled"] for r in known),
            "selected_allowed": sum(r.get("allowed_selected") is True for r in known),
            "outputs_on_unlabeled_other_cases": [
                {"id": r["id"], "text": r.get("text"), "explicit_help": r["explicit_help_observed"]}
                for r in rr
                if r["AI_acceptable_ids"] is None and r.get("text")
            ],
        }
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args().out))
