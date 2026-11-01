import json

import httpx
import pytest

from echotrace.llm.schemas import SECTIONS
from echotrace.util import AppError


@pytest.mark.parametrize("message_id", ["m000001", "m000247", "m009999"])
async def test_persona_evidence_policy_applies_to_distinct_records(app, message_id):
    from echotrace.llm.client import build_request, scoped_evidence_ids, LLMClient

    context = {"observations": [{"evidence": [message_id]}],
               "stats": {"average_chars": {"them": 12}}, "summary_only": False}
    request = build_request(app.state.llm, "distill_persona", app.state.llm.settings(), context)
    prompt = "\n".join(item["content"] for item in request["messages"])
    assert "统计" in prompt
    assert "observations" in prompt
    assert message_id in prompt
    allowed = scoped_evidence_ids("distill_persona", context, {message_id, "m_other", "stats.average_chars.them=12"})
    assert allowed == {message_id}
    LLMClient.validate_evidence({"evidence": [message_id]}, allowed)
    with pytest.raises(ValueError, match="未提供"):
        LLMClient.validate_evidence({"evidence": ["m_other"]}, allowed)


@pytest.mark.parametrize("corrected", [True, False])
async def test_persona_retry_distinguishes_statistics_from_message_evidence(app, monkeypatch, corrected):
    from echotrace.llm import client as client_module

    async def no_wait(_):
        pass

    monkeypatch.setattr(client_module.asyncio, "sleep", no_wait)
    requests = []

    def provider(request):
        body = json.loads(request.content)
        requests.append(body)
        evidence = ["m000001"] if corrected and len(requests) > 1 else ["stats.average_chars.them=12"]
        sections = [{"key": key, "title": key, "items": []} for key in SECTIONS]
        sections[1]["items"] = [{"value": "虚构观察", "evidence": evidence,
                                  "inferred": False, "confidence": 0.7, "note": ""}]
        output = {"sections": sections, "tensions": [], "unknowns": []}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(output)},
                                                        "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    app.state.llm.transport = httpx.MockTransport(provider)
    context = {"observations": [{"evidence": ["m000001"]}], "stats": {"average_chars": {"them": 12}},
               "summary_only": False}
    if corrected:
        output = await app.state.llm.call("distill_persona", context, {"m000001"})
        assert output["sections"][1]["items"][0]["evidence"] == ["m000001"]
        assert len(requests) == 2
    else:
        with pytest.raises(AppError) as error:
            await app.state.llm.call("distill_persona", context, {"m000001"})
        assert error.value.code == "LLM_OUTPUT_INVALID"
        assert len(requests) == 3
    retry = requests[1]["messages"][-1]["content"]
    assert "统计" in retry and "observations" in retry
    assert "不能" in retry and "evidence" in retry
