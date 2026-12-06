"""Local-only development diagnosis; never calibrate, freeze, enable proposals or send replies."""

import argparse
import asyncio
import copy
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_models.response_need import FALLBACK_GUIDANCE
from experiments.small_models.short_corpus import ShortPipeline
from scripts.benchmark_reply_router import (
    REPO,
    SETTINGS,
    ExperimentOllama,
    digest,
    model_identity,
    read_json,
    write_json,
)

REVIEW = REPO / "docs/verification/short-corpus/2026-12-03-key-review"
CORPUS = REPO / "tests/fixtures/short_corpus/v1/corpus.json"


def load_cases():
    rows = read_json(REVIEW / "cases.json")
    if len(rows) != 16 or any(r["usage"] != "development_reviewed_only" for r in rows):
        raise ValueError("Only the selected16 development cases are allowed")
    return rows


class DiagnosticClient(ExperimentOllama):
    def __init__(self):
        super().__init__(dict(SETTINGS))
        self.trace = []
        self.stage = None

    async def _post(self, path, payload):
        record = {
            "path": path,
            "stage": self.stage
            or ("judgment" if "format" in payload else ("embedding" if path == "/api/embed" else "selection")),
            "request": copy.deepcopy(payload),
        }
        self.trace.append(record)
        started = perf_counter()
        try:
            response = await super()._post(path, payload)
            # Keep chat raw output, including malformed JSON. Embedding vectors are not judgments.
            record["response"] = (
                copy.deepcopy(response)
                if path == "/api/chat"
                else {"embedding_count": len(response.get("embeddings", []))}
            )
            return response
        except Exception as exc:
            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            record["ms"] = round((perf_counter() - started) * 1000, 3)


async def brief_draft(client, row):
    """Same local model, draft only; not production Advisor and never an authority grant."""
    payload = {
        "model": SETTINGS["selector_model"],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 128, "num_ctx": 16384},
        "messages": [
            {
                "role": "system",
                "content": FALLBACK_GUIDANCE
                + "场景是普通社交代答，仅生成一条供本人审阅的日常回复草稿。自然的一句感叹/哈哈即可结束，追问或建议不比短反应更高级。"
                "只依据已知上下文检查限制，不要求证明所有潜在限制都不存在。"
                "没有任务承接授权；不得答应替本人修复/执行，也不得用发来我看看等表达形成承接期待。"
                "明确交付/本人决定或承诺需要本人处理时，只输出[待本人处理]，不要敷衍或伪称完成。"
                "不要解释写作过程或提供多个选项，只输出一句。",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"ordered_messages": row["messages"], "own_unsent_draft": row["draft"]}, ensure_ascii=False
                ),
            },
        ],
    }
    if len(json.dumps(payload, ensure_ascii=False).encode()) + 128 + 1024 > 16384:
        raise ValueError("fallback request over budget")
    client.stage = "local_fallback_draft"
    try:
        response = await client._post("/api/chat", payload)
        if response.get("done_reason") == "length":
            return None, "truncated"
        text = response["message"]["content"].strip()
        return text or None, "generated_draft"
    finally:
        client.stage = None


def latency_summary(values):
    values = sorted(values)
    return {
        "p50": statistics.median(values) if values else None,
        "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
        "max": max(values) if values else None,
        "method": "p50 median; p95 nearest-rank; milliseconds",
    }


async def run(output):
    rows = load_cases()
    # Refuse to overwrite evidence from earlier runs.
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "kind": "development_diagnostic_only",
        "cases": 16,
        "limit": 5,
        "min_similarity": -1,
        "allow_existing_ai_drafts_for_experiment": True,
        "proposals_enabled": False,
        "automatic_delivery": False,
        "task_acceptance_authorized": False,
        "calibration": "paused",
        "freeze": "paused",
        "final_test": "not_opened",
        "human_quality_review": "pending",
        "review_source": "user_supplied_AI_review",
        "files": {"cases": digest(REVIEW / "cases.json"), "corpus": digest(CORPUS), "runner": digest(Path(__file__))},
        "source_fingerprints": {
            name: digest(REPO / name)
            for name in (
                "experiments/small_models/short_corpus.py",
                "experiments/small_models/response_need.py",
                "experiments/small_models/intent.py",
                "echotrace/router/ollama.py",
                "scripts/benchmark_reply_router.py",
            )
        },
    }
    write_json(output / "config.json", config)
    try:
        models = await model_identity()  # restricted loopback inventory, no download
    except Exception as exc:
        write_json(
            output / "startup-error.json",
            {"stage": "model_inventory", "error": {"type": type(exc).__name__, "message": str(exc)}},
        )
        raise
    write_json(output / "models.json", models)
    client = DiagnosticClient()
    pipeline = ShortPipeline(client, read_json(CORPUS), allow_drafts=True)
    results = []
    with (output / "results.jsonl").open("w") as stream:
        for index, row in enumerate(rows):
            start = perf_counter()
            trace_start = len(client.trace)
            cached_before = len(pipeline.retriever.cache)
            record = {
                "review_id": row["review_id"],
                "id": row["id"],
                "ordered_messages": row["messages"],
                "own_unsent_draft": row["draft"],
                "delivery": "diagnostic_only_not_sent",
                "authority": "not_established_by_dialogue_or_model",
                "retriever_cache_before": cached_before,
                "model_cold_state": "unknown_existing_service",
                "sequence_index": index,
            }
            try:
                result = await pipeline.run(
                    {"draft": row["draft"], "recent_text": "", "consent": True},
                    row["messages"],
                    limit=5,
                    min_similarity=-1,
                )
                record["pipeline"] = result
                record["program_decision_reason"] = result.get("reason")
                record["final_draft"] = result.get("text")
                record["final_source"] = "corpus" if result["route"] == "fast" else None
                if result["route"] == "fallback":
                    text, state = await brief_draft(client, row)
                    record.update(final_draft=text, final_source="local_fallback_draft", fallback_state=state)
                # No gold labels or AI review decisions are passed into either model.
            except Exception as exc:  # noqa: BLE001 - retain unexpected per-case failures as evidence
                record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            record["model_judgment_called"] = any(t["stage"] == "judgment" for t in client.trace[trace_start:])
            record["trace"] = client.trace[trace_start:]
            record["end_to_end_ms"] = round((perf_counter() - start) * 1000, 3)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            results.append(record)
            print(
                row["review_id"],
                record.get("pipeline", {}).get("reason"),
                repr(record.get("final_draft")),
                record["end_to_end_ms"],
                flush=True,
            )
    write_json(
        output / "summary.json",
        {
            "cases": len(results),
            "pipeline_routes": dict(Counter(r.get("pipeline", {}).get("route", "error") for r in results)),
            "program_reasons": dict(Counter(r.get("program_decision_reason", "error") for r in results)),
            "model_judgment_called": sum(r.get("model_judgment_called", False) for r in results),
            "end_to_end_ms": latency_summary([r["end_to_end_ms"] for r in results]),
            "quality": "pending; no naturalness/pass rate inferred from valid output",
            "cloud_calls": 0,
            "production_advisor_calls": 0,
            "actual_delivery": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.out))
