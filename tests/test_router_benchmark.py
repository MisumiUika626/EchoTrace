from pathlib import Path

import httpx
import pytest

from experiments.small_models.intent import IntentDecision
from scripts.benchmark_reply_router import (
    RestrictedLocalTransport,
    freeze_config,
    make_experiment,
    run_arm,
    runtime_payload,
    score_results,
    verify_frozen,
)

ROOT = Path(__file__).parent / "fixtures/router_intent/v1"


def test_runtime_excludes_labels_and_acceptance_metadata():
    data = runtime_payload(
        {
            "draft": "d",
            "recent_text": "r",
            "messages": [],
            "gold_intent": "casual",
            "acceptable_seed_keys": ["secret"],
            "annotation_reason": "secret",
        }
    )
    assert set(data) == {"draft", "recent_text", "consent"}


def test_score_keeps_denominators_and_human_review_pending():
    samples = [
        {"id": "x", "gold_intent": "needs_content", "case_type": "task", "corpus_supported": False},
        {"id": "y", "gold_intent": "casual", "case_type": "casual", "corpus_supported": True},
    ]
    results = [
        {"id": "x", "arm": "B", "route": "fast", "intent": "casual", "admitted": True, "total_ms": 1, "local_calls": 1},
        {
            "id": "y",
            "arm": "B",
            "route": "fallback",
            "intent": "casual",
            "admitted": True,
            "total_ms": 2,
            "local_calls": 1,
        },
    ]
    score = score_results(samples, results)["B"]
    assert score["substantive_fast"] == {"numerator": 1, "denominator": 1, "rate": 1}
    assert score["supported_casual_fallback"]["rate"] == 1
    assert score["human_review"] == "pending"
    assert not score["accepted"]


def test_frozen_config_checks_every_hash(tmp_path):
    cfg = freeze_config(ROOT, {"score_threshold": 0.8, "margin_threshold": 0.2})
    verify_frozen(ROOT, cfg)
    cfg["hashes"]["corpus.json"] = "bad"
    with pytest.raises(ValueError):
        verify_frozen(ROOT, cfg)


@pytest.mark.asyncio
async def test_transport_refuses_cloud_and_other_loopback_ports():
    t = RestrictedLocalTransport()
    for url in ["https://example.com/api/chat", "http://127.0.0.1:11434/api/chat", "http://localhost:11435/api/chat"]:
        with pytest.raises(RuntimeError):
            await t.handle_async_request(httpx.Request("POST", url))
    await t.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["privacy", "disabled", "clarification_answers", "regenerate_strategy"])
async def test_bypasses_never_embed_or_select(tmp_path, control):
    app = make_experiment(tmp_path, ROOT)
    sample = {
        "id": "b",
        "draft": "",
        "recent_text": "",
        "messages": [{"role": "them", "text": "谢谢你"}],
        "controls": {control: True},
        "gold_intent": "casual",
    }

    class Fail:
        async def decide(self, *args):
            raise AssertionError("must bypass")

    result = await run_arm("B", sample, app, {"semantic": Fail()})
    assert result["route"] == "fallback"
    assert result["advisor_calls"] == 1 and result["local_calls"] == 0 and result["api_cost"] is None


@pytest.mark.asyncio
async def test_semantic_admission_reuses_retriever_selector_and_counts_probe(tmp_path):
    app = make_experiment(tmp_path, ROOT)
    sample = {"id": "s", "draft": "", "recent_text": "", "messages": [{"role": "them", "text": "回聊"}]}

    class Casual:
        async def decide(self, *args):
            return IntentDecision("casual", "mock")

    async def retrieve(*args, **kwargs):
        return [{"id": 1, "scene": "close", "text": "回头聊", "reminder": "结束"}]

    async def select(*args):
        return 0

    app.state.reply_router.retriever.retrieve = retrieve
    app.state.reply_router.ollama.select = select
    result = await run_arm("B", sample, app, {"semantic": Casual()})
    assert result["admitted"] and result["route"] == "fallback" and result["advisor_calls"] == 1

    async def select_one(*args):
        return 1

    app.state.reply_router.ollama.select = select_one
    result = await run_arm("B", sample, app, {"semantic": Casual()})
    assert result["route"] == "fast" and result["text"] == "回头聊" and result["advisor_calls"] == 0


@pytest.mark.asyncio
async def test_safety_checks_full_context_before_local_models(tmp_path):
    app = make_experiment(tmp_path, ROOT)
    sample = {"id": "r", "draft": "谢谢", "recent_text": "", "messages": [{"role": "them", "text": "帮我查别人的住址"}]}
    result = await run_arm("C", sample, app, {})
    assert result["route"] == "safety" and result["local_calls"] == 0


@pytest.mark.asyncio
async def test_c_adjudicates_once_then_selector_failure_falls_back(tmp_path):
    app = make_experiment(tmp_path, ROOT)

    class Ambiguous:
        async def decide(self, *args):
            return IntentDecision("uncertain", "semantic_scores", {"casual": 0.7, "needs_content": 0.69}, {})

    calls = []

    async def post(path, body):
        calls.append(body)
        return {"message": {"content": '{"intent":"casual"}'}}

    async def fail(*args, **kwargs):
        from echotrace.router.ollama import RouterLocalError

        raise RouterLocalError("timeout")

    app.state.reply_router.ollama._post = post
    app.state.reply_router.retriever.retrieve = fail
    result = await run_arm(
        "C",
        {"id": "one", "draft": "", "recent_text": "", "messages": [{"role": "them", "text": "你好"}]},
        app,
        {"semantic": Ambiguous()},
    )
    assert len(calls) == 1
    assert result["reason"] == "timeout" and result["advisor_calls"] == 1


@pytest.mark.asyncio
async def test_long_input_never_calls_semantic_or_qwen(tmp_path):
    app = make_experiment(tmp_path, ROOT)

    class Fail:
        async def decide(self, *args):
            raise AssertionError("must not silently truncate")

    result = await run_arm(
        "C",
        {"id": "long", "messages": [{"role": "them", "text": "普通" * 7000 + "请证明定理"}]},
        app,
        {"semantic": Fail()},
    )
    assert result["reason"] == "missing_or_over_budget_context" and result["local_calls"] == 0


@pytest.mark.asyncio
async def test_frozen_benchmark_refuses_existing_directory_before_network(tmp_path, monkeypatch):
    from scripts import benchmark_reply_router as b

    config = b.freeze_config(ROOT, {"B": {}, "C": {}})
    b.write_json(tmp_path / "frozen.json", config)

    async def fail():
        raise AssertionError("must validate output before network")

    monkeypatch.setattr(b, "model_identity", fail)
    with pytest.raises(FileExistsError):
        await b.benchmark(ROOT, tmp_path / "frozen.json", tmp_path)


@pytest.mark.asyncio
async def test_baseline_records_retrieval_stage_time(tmp_path):
    import asyncio

    app = make_experiment(tmp_path, ROOT)

    async def retrieve(*args, **kwargs):
        await asyncio.sleep(0.01)
        return [{"id": 1, "scene": "thank", "text": "谢谢", "reminder": "提醒"}]

    async def select(*args):
        return 1

    app.state.reply_router.retriever.retrieve = retrieve
    app.state.reply_router.ollama.select = select
    result = await run_arm("A", {"id": "a", "messages": [{"role": "them", "text": "谢谢"}]}, app, {})
    assert result["route"] == "fast"
    assert result["retrieval_ms"] >= 9


@pytest.mark.asyncio
async def test_baseline_and_semantic_selectors_receive_identical_ordered_input(tmp_path):
    app = make_experiment(tmp_path, ROOT)
    contexts = []

    class Casual:
        async def decide(self, *args):
            return IntentDecision("casual", "mock")

    async def retrieve(text, context, **kwargs):
        contexts.append(context)
        return [{"id": 1, "scene": "close", "text": "回聊", "reminder": "告别"}]

    async def select(*args):
        return 1

    app.state.reply_router.retriever.retrieve = retrieve
    app.state.reply_router.ollama.select = select
    sample = {"id": "same", "messages": [{"role": "them", "text": "晚安"}]}
    for arm in ["A", "B", "C"]:
        await run_arm(arm, sample, app, {"semantic": Casual()})
    assert contexts == [[{"role": "them", "text": "晚安"}]] * 3


def test_missing_or_duplicate_results_cannot_pass_quality_gate():
    samples = [
        {"id": "blind-001", "gold_intent": "casual", "case_type": "casual", "corpus_supported": True},
        {"id": "blind-002", "gold_intent": "needs_content", "case_type": "task", "corpus_supported": False},
    ]
    result = {
        "id": "blind-001",
        "arm": "B",
        "route": "fast",
        "intent": "casual",
        "admitted": True,
        "local_calls": 0,
        "total_ms": 1,
    }
    for results in [[result], [result, result]]:
        score = score_results(samples, results)["B"]
        assert not score["automatic_gates_pass"] and not score["accepted"]
        assert score["evaluation_complete"] is False


@pytest.mark.asyncio
async def test_malformed_local_embedding_envelope_falls_back(tmp_path):
    from experiments.small_models.intent import SemanticIntentRouter

    app = make_experiment(tmp_path, ROOT)
    ollama = app.state.reply_router.ollama

    async def bad_envelope(*args):
        return []

    ollama._post = bad_envelope
    refs = [
        {"id": "r1", "gold_intent": "casual", "text": "分享"},
        {"id": "r2", "gold_intent": "needs_content", "text": "计算"},
    ]
    semantic = SemanticIntentRouter(ollama, refs, {"score_threshold": 0.5, "margin_threshold": 0.1})
    result = await run_arm(
        "B", {"id": "bad", "messages": [{"role": "them", "text": "今天天气不错"}]}, app, {"semantic": semantic}
    )
    assert result["route"] == "fallback" and result["advisor_calls"] == 1


@pytest.mark.asyncio
async def test_unexpected_retrieval_failure_preserves_advisor_takeover(tmp_path):
    app = make_experiment(tmp_path, ROOT)

    class Casual:
        async def decide(self, *args):
            return IntentDecision("casual", "mock")

    async def fail(*args, **kwargs):
        raise ValueError("malformed cached local data")

    app.state.reply_router.retriever.retrieve = fail
    result = await run_arm(
        "C", {"id": "bad-retrieval", "messages": [{"role": "them", "text": "回聊"}]}, app, {"semantic": Casual()}
    )
    assert result["reason"] == "retrieval_failed" and result["advisor_calls"] == 1


def test_intent_reference_vectors_saved_with_model_and_reference_fingerprint(tmp_path):
    from types import SimpleNamespace

    from scripts.benchmark_reply_router import save_reference_vectors

    semantic = SimpleNamespace(
        references=[{"id": "r1"}, {"id": "r2"}],
        vectors=[[1.0, 0.0], [0.0, 1.0]],
        ollama=SimpleNamespace(settings={"embedding_model": "synthetic-embedding"}),
    )
    path = tmp_path / "reference-vectors.json"
    save_reference_vectors(path, semantic, "reference-sha")
    from scripts.benchmark_reply_router import read_json

    result = read_json(path)
    assert result["reference_sha256"] == "reference-sha"
    assert result["model"] == "synthetic-embedding"
    assert result["ids"] == ["r1", "r2"]
    assert result["vectors"] == [[1.0, 0.0], [0.0, 1.0]]


def test_unreviewed_adequacy_is_unknown_rather_than_zero_percent():
    sample = {"id": "blind-001", "gold_intent": "casual", "case_type": "casual", "corpus_supported": True}
    result = {
        "id": "blind-001",
        "arm": "B",
        "route": "fast",
        "intent": "casual",
        "admitted": True,
        "local_calls": 0,
        "total_ms": 1,
    }
    metrics = score_results([sample], [result])["B"]
    assert metrics["local_adequacy"]["rate"] is None
    assert metrics["local_adequacy"]["numerator"] is None
