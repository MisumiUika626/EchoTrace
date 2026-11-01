"""Small fictional material and injected provider failures; no live service."""
import asyncio
import json

import httpx
import pytest

from echotrace.distill.full_reduce import map_chunk
from echotrace.util import dumps
from test_large_distill import extraction_job


@pytest.mark.parametrize("texts", [
    ["周末先看天气。", "若下雨就改室内。", "下周的分工我再确认。"],
    ["嗯", "改天再说"],
    ["只谈一次约饭，没有第三方评价。"],
    ["我说过：‘明天一定到’，但那是引用别人的话。", "实际还没定。"],
    ["上月我想去。", "现在我不想去了。"],
])
async def test_fictional_material_can_yield_empty_map_without_invented_claims(app, tmp_path, texts):
    messages = [{"id": f"m{index:06d}", "sequence": index - 1, "sender": "them",
                 "text": value, "ts": index} for index, value in enumerate(texts, 1)]
    requests = []

    def provider(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps({"findings": [], "open_questions": ["材料不足"]})},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        })

    app.state.llm.transport = httpx.MockTransport(provider)
    result = await map_chunk(app.state.llm, app.state.jobs, extraction_job(app.state), {},
                             messages, {message["id"] for message in messages},
                             tmp_path / "empty-map.json", "fixture-v1", target_name="虚构人物")
    assert result["status"] == "succeeded"
    assert result["output"]["findings"] == []
    assert len(requests) == 1
    for message in messages:
        assert message["text"] in requests[0]["messages"][-1]["content"]


async def test_network_failure_stops_full_map_without_repeating_same_request(app, tmp_path):
    calls = []

    def provider(request):
        calls.append(request)
        raise httpx.ConnectError("fictional outage")

    app.state.llm.transport = httpx.MockTransport(provider)
    messages = [{"id": "m000001", "sequence": 0, "sender": "them",
                 "text": "虚构人物说先看天气。", "ts": 1}]
    result = await map_chunk(app.state.llm, app.state.jobs, extraction_job(app.state), {},
                             messages, {"m000001"}, tmp_path / "network.json", "fixture-v1")
    assert result["status"] == "failed"
    assert result["error"]["code"] == "LLM_UNREACHABLE"
    assert len(calls) == 1


async def test_http_400_is_configuration_failure_with_one_request(app, tmp_path):
    calls = []

    def provider(request):
        calls.append(1)
        return httpx.Response(400, json={"error": "fictional unsupported model"})

    app.state.llm.transport = httpx.MockTransport(provider)
    messages = [{"id": "m000001", "sequence": 0, "sender": "them", "text": "虚构原话。", "ts": 1}]
    result = await map_chunk(app.state.llm, app.state.jobs, extraction_job(app.state), {},
                             messages, {"m000001"}, tmp_path / "bad-request.json", "fixture-v1")
    assert result["status"] == "failed"
    assert result["error"]["code"] == "LLM_BAD_REQUEST"
    assert len(calls) == 1


async def test_asymmetric_speakers_cannot_promote_other_persons_claim(app, tmp_path, monkeypatch):
    import echotrace.llm.client as client_module

    async def no_wait(_):
        pass

    monkeypatch.setattr(client_module.asyncio, "sleep", no_wait)
    messages = [
        {"id": "m000001", "sequence": 0, "sender": "me", "text": "我觉得她总是先确认时间。", "ts": 1},
        {"id": "m000002", "sequence": 1, "sender": "them", "text": "嗯。", "ts": 2},
    ]
    calls = []

    def provider(request):
        calls.append(json.loads(request.content))
        output = ({"findings": [{"topic": "安排", "value": "她总是先确认时间", "evidence": ["m000001"],
                                 "source_kind": "direct", "inferred": False, "confidence": .8,
                                 "note": "", "quote": ""}], "open_questions": []}
                  if len(calls) == 1 else {"findings": [], "open_questions": ["对方只回复了嗯，无法确认稳定习惯"]})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps(output)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        })

    app.state.llm.transport = httpx.MockTransport(provider)
    result = await map_chunk(app.state.llm, app.state.jobs, extraction_job(app.state), {},
                             messages, {"m000001", "m000002"}, tmp_path / "asymmetric.json", "fixture-v1")
    assert result["status"] == "succeeded"
    assert result["output"]["findings"] == []
    assert len(calls) == 2
    assert "目标本人发言" in calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize(("response_content", "finish_reason", "expected_calls", "expected_code"), [
    ("{broken-json", "stop", 2, "LLM_OUTPUT_INVALID"),
    ("{\"findings\":[]", "length", 1, "LLM_OUTPUT_TRUNCATED"),
])
async def test_invalid_or_truncated_map_is_bounded(app, tmp_path, monkeypatch,
                                                    response_content, finish_reason, expected_calls, expected_code):
    import echotrace.llm.client as client_module

    async def no_wait(_):
        pass

    monkeypatch.setattr(client_module.asyncio, "sleep", no_wait)
    calls = []

    def provider(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": response_content}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        })

    app.state.llm.transport = httpx.MockTransport(provider)
    messages = [{"id": "m000001", "sequence": 0, "sender": "them", "text": "虚构原话。", "ts": 1}]
    result = await map_chunk(app.state.llm, app.state.jobs, extraction_job(app.state), {},
                             messages, {"m000001"}, tmp_path / "invalid-map.json", "fixture-v1")
    assert result["status"] == "failed"
    assert result["error"]["code"] == expected_code
    assert len(calls) == expected_calls
    if finish_reason == "length":
        assert calls[0]["max_tokens"] == 8192


async def test_paused_mock_request_resumes_from_same_fictional_scope(app, tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []
    messages = [{"id": "m000001", "sequence": 0, "sender": "them", "text": "先确认时间。", "ts": 1}]
    path = tmp_path / "paused-map.json"

    async def blocked(request):
        calls.append(1)
        started.set()
        await release.wait()
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps({"findings": [], "open_questions": []})},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        })

    app.state.llm.transport = httpx.MockTransport(blocked)

    async def handler(job_id, payload):
        return await map_chunk(app.state.llm, app.state.jobs, job_id, payload, messages,
                               {"m000001"}, path, "same-fictional-scope")

    app.state.jobs.handlers["distill"] = handler
    job = app.state.jobs.create("distill", {"contact_id": 1})
    await asyncio.wait_for(started.wait(), 5)
    await app.state.jobs.cancel(job["id"], pause=True)
    assert app.state.jobs.get(job["id"])["status"] == "paused"
    assert not path.exists()
    release.set()
    resumed = app.state.jobs.resume(job["id"])
    await app.state.jobs.tasks[resumed["id"]]
    result = app.state.jobs.get(job["id"])
    assert result["status"] == "succeeded"
    assert result["result"]["status"] == "succeeded"
    assert len(calls) == 2
