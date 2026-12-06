import hashlib
import json

import httpx
import pytest

from echotrace.distill.full_reduce import (
    deduplicate_findings,
    map_chunk,
    plan_reduce_groups,
    reduce_findings,
    validate_findings,
)
from echotrace.distill.pipeline import map_request_fingerprint, reusable_chunk_result, phase4_failure
from echotrace.distill.planner import full_map_context, stage_context
from echotrace.distill.radar import timeline_events
from echotrace.llm.schemas import SCHEMAS
from echotrace.util import AppError, dumps, read_json, write_json
from test_large_distill import extraction_job


def _messages():
    return [
        {"id": "m000001", "sequence": 0, "sender": "me", "text": "我觉得她最近更喜欢先确认时间。", "ts": 1},
        {"id": "m000002", "sequence": 1, "sender": "them", "text": "先看看大家哪天有空，再决定去哪。", "ts": 2},
        {"id": "m000003", "sequence": 2, "sender": "them", "text": "临时变化也没关系。", "ts": 3},
    ]


def _finding(**changes):
    item = {
        "topic": "安排前确认条件",
        "value": "对方在共同安排前倾向先确认参与者的时间。",
        "evidence": ["m000002"],
        "source_kind": "direct",
        "inferred": False,
        "confidence": 0.8,
        "note": "",
        "quote": "先看看大家哪天有空",
    }
    item.update(changes)
    return item


def test_full_map_accepts_open_topic_and_direct_target_evidence():
    document = {"findings": [_finding(topic="自定义开放主题")], "open_questions": []}

    parsed = SCHEMAS["full_map"].model_validate(document).model_dump()
    validated = validate_findings(parsed, _messages(), {"m000001", "m000002", "m000003"})

    assert validated["findings"][0]["topic"] == "自定义开放主题"


async def test_full_map_repairs_only_invalid_quote_row(app):
    messages = _messages()
    valid = _finding(topic="有效观察")
    invalid = _finding(topic="错误引文", quote="虚构但不在本人发言中的句子")
    repaired = _finding(topic="错误引文", quote="先看看大家哪天有空", evidence=["m000002"])
    calls = 0

    def provider(request):
        nonlocal calls
        calls += 1
        sent = json.loads(request.content)
        if calls == 1:
            output = {"findings": [valid, invalid], "open_questions": []}
        else:
            repair = json.loads(sent["messages"][-1]["content"].split("输入：\n", 1)[-1])
            assert len(repair["output_repair"]["items"]) == 1
            assert repair["output_repair"]["items"][0]["index"] == 1
            assert "quote" in repair["output_repair"]["items"][0]["error"]
            assert [message["id"] for message in repair["messages"]] == ["m000002"]
            output = {"findings": [repaired]}
        return httpx.Response(200, json={"choices": [{"message": {"content": dumps(output)},
                                                    "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                                                   "total_tokens": 150}})

    app.state.llm.transport = httpx.MockTransport(provider)
    output = await app.state.llm.call("full_map", full_map_context(messages, ["m000002", "m000003"], "虚构人物"),
                                      {m["id"] for m in messages}, validator=lambda doc: validate_findings(
                                          doc, messages, {m["id"] for m in messages}), max_attempts=2)

    assert calls == 2
    assert output["findings"] == [SCHEMAS["full_map"].model_validate(
        {"findings": [valid, repaired]}).model_dump()["findings"][0],
                                  SCHEMAS["full_map"].model_validate(
        {"findings": [valid, repaired]}).model_dump()["findings"][1]]


async def test_full_map_resume_repairs_saved_invalid_row_without_repeating_whole_map(app):
    messages = _messages()
    valid = _finding(topic="有效观察")
    invalid = _finding(topic="错误引文", quote="不属于目标本人原话")
    context = full_map_context(messages, ["m000002", "m000003"], "虚构人物")
    job_id = extraction_job(app.state)
    suffix = hashlib.sha256(dumps(context).encode()).hexdigest()[:12]
    review = app.state.db.root / "review" / f"{job_id}-full_map-{suffix}.json"
    review.parent.mkdir(parents=True, exist_ok=True)
    write_json(review, {"raw": dumps({"findings": [valid, invalid], "open_questions": []}),
                        "needs_review": True, "error": "模型输出校验失败：quote 必须逐字出自目标本人消息"})
    calls = 0

    def provider(request):
        nonlocal calls
        calls += 1
        sent = json.loads(request.content)
        repair = json.loads(sent["messages"][-1]["content"].split("输入：\n", 1)[-1])
        assert len(repair["output_repair"]["items"]) == 1
        assert repair["output_repair"]["items"][0]["index"] == 1
        return httpx.Response(200, json={"choices": [{"message": {"content": dumps({"findings": []})},
                                                    "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                                                   "total_tokens": 150}})

    app.state.llm.transport = httpx.MockTransport(provider)
    output = await app.state.llm.call("full_map", context, {m["id"] for m in messages}, job_id,
                                      validator=lambda doc: validate_findings(
                                          doc, messages, {m["id"] for m in messages}), max_attempts=2)

    assert calls == 1
    assert len(output["findings"]) == 1
    assert output["findings"][0]["topic"] == "有效观察"
    assert review.exists()
    withdrawn = list((app.state.db.root / "review").glob("withdrawn-map-*.json"))
    assert len(withdrawn) == 1


async def test_full_map_quote_repair_sees_authored_text_without_embedded_reply(app):
    messages = [{**_messages()[1], "text": dumps({"text": "虚构本人正文",
                 "elements": [{"type": "reply", "data": {"content": "虚构嵌入引文"}}]})}]
    calls = 0

    def provider(request):
        nonlocal calls
        calls += 1
        sent = json.loads(request.content)
        if calls == 2:
            repair = json.loads(sent["messages"][-1]["content"].split("输入：\n", 1)[-1])
            assert repair["messages"][0]["text"] == "虚构本人正文"
        output = {"findings": [_finding(quote="虚构嵌入引文" if calls == 1 else "虚构本人正文")]}
        return httpx.Response(200, json={"choices": [{"message": {"content": dumps(output)},
                                                    "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                                                   "total_tokens": 150}})

    app.state.llm.transport = httpx.MockTransport(provider)
    output = await app.state.llm.call("full_map", full_map_context(messages, ["m000002"], "虚构人物"),
                                      {"m000002"}, validator=lambda doc: validate_findings(
                                          doc, messages, {"m000002"}), max_attempts=2)
    assert calls == 2
    assert output["findings"][0]["quote"] == "虚构本人正文"


def test_full_map_aggregate_checkpoint_requires_current_fingerprint():
    old = {"observations": [_finding()], "phase4_map_status": "succeeded"}
    assert reusable_chunk_result(old, "new-fingerprint", full_mode=True) is None
    current = {**old, "map_fingerprint": "new-fingerprint"}
    assert reusable_chunk_result(current, "new-fingerprint", full_mode=True) == current
    assert reusable_chunk_result(old, "new-fingerprint", full_mode=False) == old


def test_phase4_preserves_configuration_failure_code_in_job_status():
    failed = [{"chunk": "00000.json", "error": {"code": "LLM_BAD_REQUEST", "message": "虚构 HTTP 400"}},
              {"chunk": "00001.json", "error": {"code": "LLM_BAD_REQUEST", "message": "虚构 HTTP 400"}}]
    error = phase4_failure(failed)
    assert error.code == "LLM_BAD_REQUEST"
    assert "模型配置" in error.message
    assert "虚构" not in error.message


def test_phase4_quote_failure_reports_safe_reason_and_recovery():
    failed = [{"chunk": "00000.json", "error": {"code": "LLM_OUTPUT_INVALID",
              "message": "模型输出校验失败：quote 必须逐字出自目标本人消息"}}]

    error = phase4_failure(failed)

    assert error.code == "PHASE4_INCOMPLETE"
    assert "引文" in error.message
    assert "局部修复" in error.message


def test_phase4_preserves_budget_failure_instead_of_calling_it_model_output():
    failed = [{"chunk": "00000.json", "error": {"code": "TOKEN_BUDGET_EXCEEDED",
              "message": "已到 token 预算上限，检查点已保存。提高预算后可继续。"}}]

    error = phase4_failure(failed)

    assert error.code == "TOKEN_BUDGET_EXCEEDED"
    assert "预算" in error.message


def test_full_map_context_identifies_named_target_and_other_speaker():
    context = full_map_context(_messages(), ["m000002"], "111")

    assert context == {
        "messages": _messages(),
        "first_coverage_ids": ["m000002"],
        "target_name": "111",
        "role_contract": {
            "them": "目标人物 111",
            "me": "与目标人物对话的另一位发言人",
        },
    }
    assert stage_context("full_map", _messages(), "111", {}, ["m000002"]) == context


async def test_full_map_execution_uses_the_planned_role_contract(app, tmp_path, monkeypatch):
    captured = {}

    async def fake_call(stage, context, *_args, **_kwargs):
        captured.update({"stage": stage, "context": context})
        return {"findings": [_finding()], "open_questions": []}

    monkeypatch.setattr(app.state.llm, "call", fake_call)
    job_id = extraction_job(app.state)

    result = await map_chunk(app.state.llm, app.state.jobs, job_id, {}, _messages(),
                             {"m000002"}, tmp_path / "map.json", "same", target_name="111")

    assert result["status"] == "succeeded"
    assert captured == {
        "stage": "full_map",
        "context": full_map_context(_messages(), ["m000002"], "111"),
    }


async def test_full_map_rendered_request_explicitly_names_target_sender_role(app, tmp_path):
    prompts = []

    def provider(request):
        body = json.loads(request.content)
        prompts.append(body["messages"][-1]["content"])
        output = {"findings": [_finding()], "open_questions": []}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps(output)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        })

    app.state.llm.transport = httpx.MockTransport(provider)
    job_id = extraction_job(app.state)

    result = await map_chunk(app.state.llm, app.state.jobs, job_id, {}, _messages(),
                             {"m000002"}, tmp_path / "map.json", "same", target_name="111")

    assert result["status"] == "succeeded"
    assert len(prompts) == 1
    assert 'sender="them" 明确表示目标人物' in prompts[0]
    assert 'sender="me" 明确表示与目标人物对话的另一位发言人' in prompts[0]
    assert '"target_name":"111"' in prompts[0]
    assert '"them":"目标人物 111"' in prompts[0]


def test_full_map_target_name_is_data_even_when_it_looks_like_template_syntax(app):
    context = full_map_context(_messages(), ["m000002"], "{{context}}")

    rendered = app.state.llm.render("full_map", context)

    assert '"target_name":"{{context}}"' in rendered
    assert '"them":"目标人物 {{context}}"' in rendered


def test_full_map_request_fingerprint_changes_with_role_context():
    common = ({"model": "fiction"}, "map prompt", "quotes prompt")

    first = map_request_fingerprint(
        _messages(), *common, full_map_context(_messages(), ["m000002"], "111")
    )
    second = map_request_fingerprint(
        _messages(), *common, full_map_context(_messages(), ["m000002"], "{{context}}")
    )

    assert first != second


def test_full_map_rejects_unverified_zero_padding_and_duplicates():
    for evidence in (["m00002"], ["m000002", "m000002"]):
        with pytest.raises(ValueError):
            validate_findings({"findings": [_finding(evidence=evidence)]},
                              _messages(), {"m000002"})


def test_open_topic_can_explicitly_feed_timeline(app, imported):
    cid, _ = imported
    finding = _finding(timeline_event=True)

    events = timeline_events(app.state.db, cid, [finding])

    assert len(events) == 1
    assert events[0]["evidence"] == ["m000002"]


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"evidence": ["m999999"]}, "授权范围"),
        ({"evidence": ["m000002", "m000002"]}, "重复"),
        ({"evidence": ["m000001"]}, "目标本人"),
        ({"source_kind": "reported", "evidence": ["m000001"], "note": ""}, "转述"),
        ({"source_kind": "inference", "inferred": True, "note": ""}, "推断"),
        ({"quote": "并不存在的逐字原话"}, "逐字"),
    ],
)
def test_evidence_validator_rejects_unauthorized_or_misattributed_findings(changes, match):
    document = {"findings": [_finding(**changes)], "open_questions": []}

    with pytest.raises(ValueError, match=match):
        validate_findings(document, _messages(), {"m000001", "m000002", "m000003"})


def test_reported_claim_from_other_speaker_requires_explicit_limit():
    document = {"findings": [_finding(
        source_kind="reported", evidence=["m000001"], inferred=True,
        note="这是另一位发言人的转述，未得到目标本人确认。", quote="",
    )], "open_questions": []}

    validated = validate_findings(document, _messages(), {"m000001", "m000002"})

    assert validated["findings"][0]["source_kind"] == "reported"


def test_overlap_deduplication_merges_evidence_without_voting_twice():
    first = _finding(evidence=["m000002"], confidence=0.7)
    duplicate = _finding(evidence=["m000002", "m000003"], confidence=0.9)
    distinct = _finding(topic="面对变化", value="对方允许安排临时调整。",
                        evidence=["m000003"], quote="临时变化也没关系")

    result = deduplicate_findings([first, duplicate, distinct])

    assert len(result) == 2
    assert result[0]["evidence"] == ["m000002", "m000003"]
    assert result[0]["confidence"] == 0.9
    assert result[1]["topic"] == "面对变化"


def test_owned_ids_prevent_overlap_only_observation_from_becoming_new_output():
    document = {"findings": [_finding(evidence=["m000002"])], "open_questions": []}

    with pytest.raises(ValueError, match="首次覆盖"):
        validate_findings(document, _messages(), {"m000001", "m000002", "m000003"},
                          owned_ids={"m000003"})


async def test_full_map_repairs_once_then_reuses_success_checkpoint(app, tmp_path, monkeypatch):
    import echotrace.llm.client as client_module

    async def no_wait(_):
        pass

    monkeypatch.setattr(client_module.asyncio, "sleep", no_wait)
    calls = []

    def provider(request):
        body = json.loads(request.content)
        calls.append(body)
        output = {"findings": [_finding(quote="不属于目标本人原话" if len(calls) == 1 else "先看看大家哪天有空")],
                  "open_questions": []}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps(output)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        })

    app.state.llm.transport = httpx.MockTransport(provider)
    job_id = extraction_job(app.state)
    path = tmp_path / "map.json"
    first = await map_chunk(app.state.llm, app.state.jobs, job_id, {}, _messages(),
                            {"m000002"}, path, "same")
    second = await map_chunk(app.state.llm, app.state.jobs, job_id, {}, _messages(),
                             {"m000002"}, path, "same")

    assert first == second
    assert first["status"] == "succeeded"
    assert len(calls) == 2
    repair = json.loads(calls[1]["messages"][-1]["content"].split("输入：\n", 1)[-1])["output_repair"]
    assert len(repair["items"]) == 1
    assert "quote" in repair["items"][0]["error"]


async def test_full_map_does_not_autocorrect_plausible_evidence_id(app, tmp_path, monkeypatch):
    import echotrace.llm.client as client_module

    async def no_wait(_):
        pass

    monkeypatch.setattr(client_module.asyncio, "sleep", no_wait)
    calls = []

    def provider(request):
        calls.append(json.loads(request.content))
        output = {"findings": [_finding(evidence=["m00002" if len(calls) == 1 else "m000002"])],
                  "open_questions": []}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps(output)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        })

    app.state.llm.transport = httpx.MockTransport(provider)
    result = await map_chunk(app.state.llm, app.state.jobs, extraction_job(app.state), {},
                             _messages(), {"m000002"}, tmp_path / "bad-id.json", "same")

    assert result["status"] == "failed"
    assert len(calls) == 2
    assert "output.findings[0].evidence" in calls[1]["messages"][-1]["content"]


async def test_full_map_stops_after_one_failed_repair_and_records_failure(app, tmp_path, monkeypatch):
    import echotrace.llm.client as client_module

    async def no_wait(_):
        pass

    monkeypatch.setattr(client_module.asyncio, "sleep", no_wait)
    calls = []

    def provider(request):
        calls.append(1)
        output = {"findings": [_finding(evidence=["m999999"])], "open_questions": []}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps(output)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        })

    app.state.llm.transport = httpx.MockTransport(provider)
    job_id = extraction_job(app.state)
    path = tmp_path / "failed-map.json"
    result = await map_chunk(app.state.llm, app.state.jobs, job_id, {}, _messages(),
                             {"m000002"}, path, "same")

    assert len(calls) == 2
    assert result["status"] == "failed"
    assert result["error"]["code"] == "LLM_OUTPUT_INVALID"
    assert read_json(path) == result


async def test_full_map_does_not_recover_old_autocorrected_review(app, tmp_path):
    s = app.state
    job_id = extraction_job(s)
    context = full_map_context(_messages(), ["m000002"], "B")
    suffix = hashlib.sha256(dumps(context).encode()).hexdigest()[:12]
    review_path = s.db.root / "review" / f"{job_id}-full_map-{suffix}.json"
    raw = dumps({"findings": [_finding(evidence=["m00002"])], "open_questions": []})
    write_json(review_path, {
        "raw": raw,
        "needs_review": True,
        "error": "模型输出校验失败：output.findings[0].evidence 引用了未提供或不属于当前人物的消息 ID",
    })
    original_review = review_path.read_bytes()
    calls = []

    def provider(request):
        calls.append(1)
        output = {"findings": [_finding(evidence=["m000002"])], "open_questions": []}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps(output)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        })

    s.llm.transport = httpx.MockTransport(provider)
    usage_before = s.db.one("SELECT COUNT(*) AS n FROM token_usage WHERE job_id=?", (job_id,))["n"]

    result = await map_chunk(s.llm, s.jobs, job_id, {}, _messages(), {"m000002"},
                             tmp_path / "map.json", "same")

    assert result["status"] == "succeeded"
    assert result["output"]["findings"][0]["evidence"] == ["m000002"]
    assert review_path.read_bytes() == original_review
    assert calls == [1]
    assert s.db.one("SELECT COUNT(*) AS n FROM token_usage WHERE job_id=?", (job_id,))["n"] > usage_before


@pytest.mark.parametrize("case", ["wrong_context", "unrepairable_id"])
async def test_full_map_does_not_recover_unrelated_or_unrepairable_review(app, tmp_path, case):
    s = app.state
    job_id = extraction_job(s)
    context = full_map_context(_messages(), ["m000002"], "B")
    review_context = {**context, "different": True} if case == "wrong_context" else context
    suffix = hashlib.sha256(dumps(review_context).encode()).hexdigest()[:12]
    evidence = ["m99999"] if case == "unrepairable_id" else ["m00002"]
    write_json(s.db.root / "review" / f"{job_id}-full_map-{suffix}.json", {
        "raw": dumps({"findings": [_finding(evidence=evidence)], "open_questions": []}),
        "needs_review": True,
        "error": "模型输出校验失败：output.findings[0].evidence 引用了未提供或不属于当前人物的消息 ID",
    })
    calls = []

    def provider(request):
        calls.append(request)
        return httpx.Response(401)

    s.llm.transport = httpx.MockTransport(provider)
    result = await map_chunk(s.llm, s.jobs, job_id, {}, _messages(), {"m000002"},
                             tmp_path / "map.json", "same")

    assert result["status"] == "failed"
    assert result["error"]["code"] == "LLM_AUTH_FAILED"
    assert len(calls) == 1
    assert not list((s.db.root / "review").glob("attribution-*.json"))


def _many_findings(count=36):
    return [_finding(topic=f"主题{index}", value=f"观察{index}：" + "甲" * 560,
                     evidence=["m000002"] if index % 2 == 0 else ["m000003"], quote="")
            for index in range(count)]


def _reduce_provider(calls, preserve=False):
    def provider(request):
        body = json.loads(request.content)
        prompt = next(message["content"] for message in body["messages"] if message["role"] == "user")
        context = json.loads([line for line in prompt.splitlines() if line.startswith("{")][-1])
        calls.append(context)
        incoming = context["findings"]
        output_findings = incoming if preserve else [incoming[0]]
        output = {"findings": output_findings, "contradictions": [], "unknowns": []}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": dumps(output)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        })
    return provider


async def test_small_full_reduce_uses_direct_request(app, tmp_path):
    calls = []
    app.state.llm.transport = httpx.MockTransport(_reduce_provider(calls))
    job_id = extraction_job(app.state)

    result = await reduce_findings(app.state.llm, app.state.jobs, job_id, {},
                                   [_finding(), _finding(topic="变化", value="允许临时调整", evidence=["m000003"], quote="")],
                                   _messages(), tmp_path / "reduce.json", "direct")

    assert result["status"] == "succeeded" and result["reduce_layers"] == 0
    assert len(calls) == 1 and calls[0]["intermediate"] is False


async def test_large_full_reduce_uses_one_deterministic_intermediate_layer(app, tmp_path):
    app.state.config.update({"llm": {"context_window": 16384, "max_tokens": 4096}})
    findings = _many_findings()
    settings = app.state.llm.settings({})
    first = plan_reduce_groups(app.state.llm, settings, findings)
    second = plan_reduce_groups(app.state.llm, settings, findings)
    assert first == second and len(first) > 1
    calls = []
    app.state.llm.transport = httpx.MockTransport(_reduce_provider(calls))
    job_id = extraction_job(app.state)

    result = await reduce_findings(app.state.llm, app.state.jobs, job_id, {}, findings,
                                   _messages(), tmp_path / "reduce.json", "layered")

    assert result["status"] == "succeeded" and result["reduce_layers"] == 1
    assert len(calls) == len(first) + 1
    assert all(call["intermediate"] is True for call in calls[:-1])
    assert calls[-1]["intermediate"] is False


async def test_full_reduce_refuses_a_second_intermediate_layer(app, tmp_path):
    app.state.config.update({"llm": {"context_window": 16384, "max_tokens": 4096}})
    findings = _many_findings()
    calls = []
    app.state.llm.transport = httpx.MockTransport(_reduce_provider(calls, preserve=True))
    job_id = extraction_job(app.state)

    with pytest.raises(AppError) as error:
        await reduce_findings(app.state.llm, app.state.jobs, job_id, {}, findings,
                              _messages(), tmp_path / "reduce.json", "too-large")

    assert error.value.code == "REDUCE_CONTEXT_TOO_LARGE"
    assert calls and all(call["intermediate"] is True for call in calls)


async def test_intermediate_checkpoints_are_bound_to_group_content(app, tmp_path):
    app.state.config.update({"llm": {"context_window": 16384, "max_tokens": 4096}})
    path = tmp_path / "reduce.json"
    first_findings = _many_findings()
    first_calls = []
    app.state.llm.transport = httpx.MockTransport(_reduce_provider(first_calls, preserve=True))
    job_id = extraction_job(app.state)
    with pytest.raises(AppError, match="一层中间归并"):
        await reduce_findings(app.state.llm, app.state.jobs, job_id, {}, first_findings,
                              _messages(), path, "first")

    second_findings = [{**item, "value": item["value"].replace("甲", "乙")}
                       for item in first_findings]
    second_calls = []
    app.state.llm.transport = httpx.MockTransport(_reduce_provider(second_calls))
    result = await reduce_findings(app.state.llm, app.state.jobs, job_id, {}, second_findings,
                                   _messages(), path, "second")

    assert result["status"] == "succeeded"
    assert second_calls and result["output"]["findings"][0]["value"].endswith("乙" * 560)
