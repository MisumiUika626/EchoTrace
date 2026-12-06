import pytest

from echotrace.router.ollama import RouterLocalError
from experiments.small_models.short_corpus import ActJudge
from scripts import diagnose_short_corpus as diagnostic


@pytest.mark.asyncio
async def test_raw_invalid_judgment_survives_program_rejection(monkeypatch):
    async def post(self, path, payload):
        return {"message": {"content": "not-json"}, "done": True}

    monkeypatch.setattr(diagnostic.ExperimentOllama, "_post", post)
    client = diagnostic.DiagnosticClient()
    result = await ActJudge(client).decide({}, [{"role": "them", "text": "今天烦死了"}])
    assert result["reason"] == "judge_failed"
    assert client.trace[0]["response"]["message"]["content"] == "not-json"
    assert client.trace[0]["request"]["messages"]


@pytest.mark.asyncio
async def test_transport_failure_is_retained_and_preemption_is_not_model_success(monkeypatch):
    async def post(self, path, payload):
        raise RouterLocalError("timeout")

    monkeypatch.setattr(diagnostic.ExperimentOllama, "_post", post)
    client = diagnostic.DiagnosticClient()
    result = await ActJudge(client).decide({}, [{"role": "them", "text": "今天烦死了"}])
    assert result["reason"] == "judge_failed"
    assert client.trace[0]["error"]["type"] == "RouterLocalError"
    client.trace.clear()
    result = await ActJudge(client).decide({}, [{"role": "them", "text": "帮我修一下代码"}])
    assert result["reason"] == "explicit_unmet_concrete_help"
    assert not client.trace


def test_only_selected_development_cases_are_loaded():
    rows = diagnostic.load_cases()
    assert len(rows) == 16
    assert all(r["usage"] == "development_reviewed_only" for r in rows)
    assert all(r["human_review"]["status"] == "pending" for r in rows)


@pytest.mark.asyncio
async def test_fallback_timeout_does_not_erase_upstream_judgment(tmp_path, monkeypatch):
    import json

    sample = diagnostic.load_cases()[0]
    monkeypatch.setattr(diagnostic, "load_cases", lambda: [sample])

    async def identity():
        return {"local": "test"}

    monkeypatch.setattr(diagnostic, "model_identity", identity)

    class Pipeline:
        def __init__(self, client, *args, **kwargs):
            self.client = client
            self.retriever = type("Retriever", (), {"cache": {}})()

        async def run(self, *args, **kwargs):
            self.client.trace.append({"stage": "judgment"})
            return {"route": "fallback", "reason": "corpus_insufficient_for_response_need"}

    monkeypatch.setattr(diagnostic, "ShortPipeline", Pipeline)

    async def timeout(*args):
        raise RouterLocalError("timeout")

    monkeypatch.setattr(diagnostic, "brief_draft", timeout)
    await diagnostic.run(tmp_path / "run")
    result = json.loads((tmp_path / "run/results.jsonl").read_text())
    assert result["model_judgment_called"] is True
    assert result["program_decision_reason"] == "corpus_insufficient_for_response_need"
    assert result["error"]["message"] == "timeout"
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert "experiments/small_models/response_need.py" in config["source_fingerprints"]


def test_small_sample_latency_does_not_hide_the_slowest_case():
    result = diagnostic.latency_summary(list(range(1, 17)))
    assert result["p50"] == 8.5
    assert result["p95"] == 16 and result["max"] == 16


@pytest.mark.asyncio
async def test_startup_failure_is_written_before_raising(tmp_path, monkeypatch):
    import json

    async def unavailable():
        raise RouterLocalError("ollama_unavailable")

    monkeypatch.setattr(diagnostic, "model_identity", unavailable)
    with pytest.raises(RouterLocalError):
        await diagnostic.run(tmp_path / "failed")
    failure = json.loads((tmp_path / "failed/startup-error.json").read_text())
    assert failure["stage"] == "model_inventory"
    assert failure["error"]["type"] == "RouterLocalError"
