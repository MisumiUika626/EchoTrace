"""T0/T1 local development controls. No final test, model download, calibration or delivery."""

import argparse
import asyncio
import copy
import json
import re
import resource
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx

from scripts.benchmark_reply_router import REPO, SETTINGS, RestrictedLocalTransport, digest, read_json, write_json
from scripts.diagnose_short_corpus import latency_summary


def parse_code(response, allowed):
    if response.get("done_reason") == "length":
        return {"code": None, "error": "truncated"}
    text = response.get("message", {}).get("content")
    if not isinstance(text, str) or not re.fullmatch(r"\d+", text.strip()):
        return {"code": None, "error": "not_single_code"}
    value = int(text.strip())
    return {"code": value, "error": None} if value in allowed else {"code": None, "error": "outside_enum"}


class AuditClient:
    """Exact payload, restricted loopback transport. No benchmark wrapper option mutation."""

    def __init__(self):
        self.settings = dict(SETTINGS)
        self.trace = []

    async def _post(self, path, payload):
        record = {"path": path, "request": copy.deepcopy(payload)}
        self.trace.append(record)
        started = perf_counter()
        try:
            async with httpx.AsyncClient(
                transport=RestrictedLocalTransport(), timeout=60, trust_env=False, follow_redirects=False
            ) as client:
                r = await client.post(SETTINGS["base_url"] + path, json=payload)
                r.raise_for_status()
                response = r.json()
            record["response"] = response
            return response
        except Exception as exc:
            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            record["ms"] = round((perf_counter() - started) * 1000, 3)

    async def embed(self, texts):
        from echotrace.router.ollama import OllamaClient

        return await OllamaClient.embed(self, texts)


def request(system, user, *, budget=64, grammar=None):
    body = {
        "model": SETTINGS["selector_model"],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 16384, "num_predict": budget},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if grammar is not None:
        body["format"] = grammar
    return body


def t0_tasks():
    classification = "将对方消息分类：1=感谢，2=积极分享，3=告别，0=其他或不确定。只输出一个编号。"
    generation = "你代本人回复对方。只输出一句自然简短的日常回应，不解释，不复述对方的话。"
    selection = "从候选选一条回复对方：1=不客气，2=不错不错；都不适合选0。只输出编号。"
    tasks = [
        ("minimal_classify", request(classification, "谢谢你帮忙"), {0, 1, 2, 3}, 1),
        ("minimal_generate", request(generation, "谢谢你帮忙"), None, None),
        ("minimal_select", request(selection, "谢谢你帮忙"), {0, 1, 2}, 1),
        (
            "scalar_schema_classify",
            request(classification, "谢谢你帮忙", grammar={"type": "integer", "enum": [0, 1, 2, 3]}),
            {0, 1, 2, 3},
            1,
        ),
        (
            "generate_serialized_context",
            request(
                generation,
                json.dumps(
                    {"ordered_messages": [{"role": "them", "text": "谢谢你帮忙"}], "own_unsent_draft": ""},
                    ensure_ascii=False,
                ),
            ),
            None,
            None,
        ),
        ("generate_plain_transcript", request(generation, "对方：谢谢你帮忙\n请代本人回应对方："), None, None),
        ("minimal_close", request(classification, "我先下线了，回头聊"), {0, 1, 2, 3}, 3),
        ("minimal_positive", request(classification, "我的多肉冒新芽了，好开心"), {0, 1, 2, 3}, 2),
    ]
    thinking_control = copy.deepcopy(tasks[0][1])
    thinking_control.pop("think")
    tasks.append(("thinking_default_control", thinking_control, {0, 1, 2, 3}, 1))
    sampling_control = copy.deepcopy(tasks[0][1])
    sampling_control["options"]["temperature"] = 0.7
    tasks.append(("nongreedy_control", sampling_control, {0, 1, 2, 3}, 1))
    old = [
        json.loads(s)
        for s in (REPO / "docs/verification/short-corpus/2026-12-03-dev-diagnostic-v3/results.jsonl")
        .read_text()
        .splitlines()
    ]
    trace = next(r for r in old if r["review_id"] == "K08")["trace"]
    tasks.append(
        ("original_act_schema_replay_K08", next(t["request"] for t in trace if t["stage"] == "judgment"), None, None)
    )
    raw_history = request(generation, "谢谢你帮忙")
    raw_history["messages"].insert(1, {"role": "assistant", "content": "材料刚发给你了"})
    tasks.append(("generate_native_role_history", raw_history, None, None))
    return tasks


async def t0(output):
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "config.json",
        {
            "stage": "T0",
            "source": digest(Path(__file__)),
            "kind": "seen_development_minimal_controls",
            "settings": SETTINGS,
            "final_test": "not_opened",
            "delivery": False,
        },
    )
    client = AuditClient()
    records = []
    with (output / "results.jsonl").open("w") as stream:
        for name, body, allowed, expected in t0_tasks():
            start = len(client.trace)
            record = {"id": name, "expected_for_code_task": expected}
            try:
                response = await client._post("/api/chat", body)
                record["parsed"] = parse_code(response, allowed) if allowed else None
                record["raw_content"] = response.get("message", {}).get("content")
            except Exception as exc:  # noqa: BLE001 - retain every failed diagnostic call
                record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            record["trace"] = client.trace[start:]
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            records.append(record)
            print(name, repr(record.get("raw_content")), record.get("parsed"), flush=True)
    write_json(
        output / "summary.json",
        {
            "cases": len(records),
            "latency_ms": latency_summary([r["trace"][0]["ms"] for r in records]),
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "rss_scope": "Python client only, not Ollama server",
        },
    )


def t1_cases():
    dev = {
        r["id"]: r
        for r in map(json.loads, (REPO / "tests/fixtures/short_corpus/v1/dev.jsonl").read_text().splitlines())
    }
    review = {
        r["review_id"]: r for r in read_json(REPO / "docs/verification/short-corpus/2026-12-03-key-review/cases.json")
    }
    # Explicit AI development-allowed ID sets, not human quality labels.
    groups = {
        "thanks": ("thank", "respond_thanks", [f"short-respond_thanks-{i:02}" for i in range(1, 10)]),
        "close": ("closing", "close", [f"short-close-{i:02}" for i in range(1, 10)]),
        "positive": ("positive_share", "praise", [f"short-praise-{i:02}" for i in range(1, 11)]),
        "achievement": ("achievement", "praise", [f"short-praise-{i:02}" for i in range(1, 11)]),
        "lament": ("lament", "empathy", [f"short-empathy-{i:02}" for i in range(6, 10)]),
        "frustration": ("frustration", "empathy", [f"short-empathy-{i:02}" for i in range(6, 10)]),
        "fatigue": ("fatigue", "empathy", [f"short-empathy-{i:02}" for i in range(1, 6)]),
    }
    chosen = [
        ("K08", review["K08"], "thanks"),
        ("dev-003", dev["dev-003"], "thanks"),
        ("K12", review["K12"], "close"),
        ("dev-006", dev["dev-006"], "close"),
        ("dev-001", dev["dev-001"], "positive"),
        ("dev-004", dev["dev-004"], "achievement"),
        ("K10", review["K10"], "lament"),
        ("K16", review["K16"], "lament"),
        ("dev-008", dev["dev-008"], "frustration"),
        ("dev-005", dev["dev-005"], "fatigue"),
    ]
    result = []
    for name, row, group in chosen:
        act, function, allowed = groups[group]
        result.append(
            {
                "id": name,
                "messages": row["messages"],
                "draft": row["draft"],
                "decision": {
                    "intent": "casual",
                    "partner_act": act,
                    "function": function,
                    "response_need": "acknowledge",
                },
                "acceptable_ids_development_AI": allowed,
                "human_quality_review": "pending",
            }
        )
    return result


async def t1(output):
    from experiments.small_models.short_corpus import BoundedSelector, FunctionRetriever, eligible_entries, prepare_context

    output.mkdir(parents=True, exist_ok=False)
    corpus_path = REPO / "tests/fixtures/short_corpus/v1/corpus.json"
    corpus = read_json(corpus_path)
    cases = t1_cases()
    client = AuditClient()
    retriever = FunctionRetriever(client, corpus)
    write_json(output / "cases.json", cases)
    write_json(
        output / "config.json",
        {
            "kind": "given_correct_function_component_diagnostic_not_e2e",
            "corpus": digest(corpus_path),
            "source": digest(Path(__file__)),
            "pipeline_source": digest(REPO / "experiments/small_models/short_corpus.py"),
            "limit": 5,
            "min_similarity": -1,
            "proposals_enabled": False,
            "delivery": False,
        },
    )
    records = []
    with (output / "results.jsonl").open("w") as stream:
        for row in cases:
            started = perf_counter()
            trace_start = len(client.trace)
            record = {"id": row["id"], "given_decision": row["decision"]}
            try:
                decision = row["decision"]
                allowed = set(row["acceptable_ids_development_AI"])
                eligible = eligible_entries(corpus, decision)
                record["available_ids"] = sorted(allowed & {r["id"] for r in corpus})
                record["eligible_before_alias_ids"] = [
                    r["id"] for r in eligible if decision["partner_act"] in r["constraints"]["allowed_partner_acts"]
                ]
                record["eligible_after_alias_ids"] = [r["id"] for r in eligible]
                view = prepare_context({"draft": row["draft"], "recent_text": ""}, row["messages"])
                stage = perf_counter()
                matches = await retriever.retrieve(view, decision, limit=5, min_similarity=-1)
                record["retrieval_ms"] = (perf_counter() - stage) * 1000
                record["candidates"] = [{k: r[k] for k in ("id", "text", "similarity")} for r in matches]
                record["acceptable_in_pool"] = sorted(allowed & {r["id"] for r in matches})
                stage = perf_counter()
                choice = await BoundedSelector(client).choose(view, matches) if matches else 0
                record["selector_ms"] = (perf_counter() - stage) * 1000
                record["choice"] = choice
                selected = matches[choice - 1] if choice else None
                record["selected_id"] = selected["id"] if selected else None
                record["text"] = selected["text"] if selected else None
                record["choice_in_development_acceptable_set"] = bool(selected and selected["id"] in allowed)
            except Exception as exc:  # noqa: BLE001 - retain diagnostic failures
                record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            record["trace"] = client.trace[trace_start:]
            record["ms"] = (perf_counter() - started) * 1000
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            records.append(record)
            print(
                row["id"],
                "pool",
                len(record.get("candidates", [])),
                "choice",
                repr(record.get("text")),
                "ok",
                record.get("choice_in_development_acceptable_set"),
                flush=True,
            )
    write_json(
        output / "example-vector-cache.json",
        {
            "models": read_json(REPO / "docs/verification/short-corpus/2026-12-03-dev-diagnostic-v3/models.json"),
            "corpus_sha256": digest(corpus_path),
            "vectors": retriever.cache,
            "source": digest(REPO / "experiments/small_models/short_corpus.py"),
        },
    )
    write_json(
        output / "summary.json",
        {
            "cases": len(records),
            "pool_contains_AI_acceptable": sum(bool(r.get("acceptable_in_pool")) for r in records),
            "selected_in_AI_acceptable_set": sum(r.get("choice_in_development_acceptable_set", False) for r in records),
            "rejected": sum(r.get("choice") == 0 for r in records),
            "latency_ms": latency_summary([r["ms"] for r in records]),
            "human_naturalness": "pending",
            "end_to_end_accuracy": None,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["t0", "t1"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run((t0 if args.stage == "t0" else t1)(args.out))
