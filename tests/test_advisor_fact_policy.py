"""The live advice request must tell the model how to handle unknown self facts."""

import json

from echotrace.app import create_app
import httpx
import pytest

from echotrace.util import AppError


def test_advice_prompt_does_not_turn_unknown_self_preferences_into_facts(tmp_path):
    app = create_app(tmp_path / "data")
    rendered = app.state.llm.render("advise_top3", {"pasted_conversation": "对方：你喜欢读什么类型的书？"})

    assert "本人历史消息" in rendered
    assert "本次输入" in rendered
    assert "偏好" in rendered
    assert "待填写" in rendered
    assert "引用编号存在" in rendered


def test_advice_prompt_preserves_time_and_causality_of_self_facts(tmp_path):
    app = create_app(tmp_path / "data")
    rendered = app.state.llm.render("advise_top3", {"pasted_conversation": "对方：你喜欢读什么类型的书？"})

    assert "已开始" in rendered
    assert "仍在持续" in rendered
    assert "拿到录用通知" in rendered
    assert "入职时间" in rendered
    assert "因果关系" in rendered


def test_advice_prompt_restricts_unknown_preference_replies_to_known_material(tmp_path):
    app = create_app(tmp_path / "data")
    rendered = app.state.llm.render("advise_top3", {"pasted_conversation": "对方：你喜欢读什么类型的书？"})

    assert "只使用本次已给出的事实" in rendered
    assert "读得很杂" in rendered
    assert "三个策略的差异只体现在语气" in rendered


def test_fact_check_prompt_distinguishes_inference_from_unsupported_fact(tmp_path):
    app = create_app(tmp_path / "data")
    rendered = app.state.llm.render("advise_fact_check", {"advice": {"options": []}})
    generation = app.state.llm.render("advise_top3", {"pasted_conversation": "对方：最近怎么样？"})

    assert "有依据的推断" in rendered
    assert "明确标记" in rendered
    assert "不能把推断改写成已确认事实" in rendered
    assert "本人的偏好" in rendered
    assert "有依据的推断" in generation


async def test_advice_accepts_numeric_ids_serialized_as_strings(app):
    option = lambda strategy, text: {
        "strategy": strategy, "text": text, "why": "依据虚构历史消息",
        "evidence": ["42"], "predicted_reaction": "可能继续交流",
        "risk": {"level": "low", "detail": "仍需用户确认"}, "follow_up": "再问一句",
    }
    output = {"situation_read": "对方提问", "options": [
        option("safe", "先回应"), option("warm", "热情回应"), option("honest", "说明真实想法")],
        "avoid": [], "confidence_note": "依据有限"}
    app.state.llm.transport = httpx.MockTransport(lambda _: httpx.Response(200, json={
        "choices": [{"message": {"content": json.dumps(output, ensure_ascii=False)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}))

    result = await app.state.llm.call("advise_top3", {"recent_messages": [{"id": 42, "text": "虚构历史消息"}]}, {42})

    assert [row["evidence"] for row in result["options"]] == [[42], [42], [42]]


async def test_advisor_rejects_unsupported_fact_in_any_topic(app, imported, monkeypatch):
    cid, _ = imported
    source = app.state.db.rows(
        "SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? LIMIT 1",
        (cid,))[0]
    calls = []
    advice = {"situation_read": "对方询问近况", "options": [
        {"strategy": strategy, "text": text, "why": "参考历史", "evidence": [source["id"]],
         "predicted_reaction": "可能回应", "risk": {"level": "low", "detail": "需核对"},
         "follow_up": "继续交流"}
        for strategy, text in (("safe", "我下个月入职了。"), ("warm", "工作已经定了！"),
                               ("honest", "我最近在考虑下一步。"))],
        "avoid": [], "confidence_note": "依据有限"}

    async def fake_call(stage, context, allowed, **kwargs):
        calls.append((stage, context))
        if stage == "advise_top3":
            return advice
        if stage == "advise_fact_check":
            return {"passed": False, "unsupported": [
                {"strategy": "safe", "claim": "我下个月入职了", "reason": "只看到录用通知，没有入职日期"}]}
        raise AssertionError(stage)

    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：工作怎么样？", "draft": ""}, {source["id"]}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    with pytest.raises(AppError) as error:
        await app.state.advisor.advise(cid, {"consent": True})

    assert error.value.code == "ADVICE_FACT_UNSUPPORTED"
    assert [stage for stage, _ in calls] == ["advise_top3", "advise_fact_check"]
    assert calls[1][1]["source_messages"][0]["text"] == source["text"]


def test_fact_review_fails_closed_when_summary_citation_is_missing(app, imported):
    cid, _ = imported
    output = {"options": [{"evidence": [12345]}]}
    context = {"summary_only": True, "recent_messages": [], "earlier_summary": []}

    with pytest.raises(AppError) as error:
        app.state.advisor.fact_sources(cid, output, context)

    assert error.value.code == "ADVICE_EVIDENCE_MISSING"


async def test_advisor_reviews_follow_up_before_publishing(app, imported, monkeypatch):
    cid, _ = imported
    source = app.state.db.rows(
        "SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? LIMIT 1",
        (cid,))[0]
    options = [{"strategy": strategy, "text": text, "why": "参考历史",
                "evidence": [source["id"]], "predicted_reaction": "可能回复",
                "risk": {"level": "low", "detail": "仍需核对"},
                "follow_up": "我下个月已经确定入职。" if strategy == "safe" else "继续聊"}
               for strategy, text in (("safe", "先回应"), ("warm", "热情回应"), ("honest", "坦率回应"))]
    advice = {"situation_read": "对方询问近况", "options": options,
              "avoid": [], "confidence_note": "依据有限"}

    async def fake_call(stage, context, allowed, **kwargs):
        if stage == "advise_top3":
            return advice
        if stage == "advise_fact_check":
            reviewed = context.get("advice", {})
            if any("入职" in option.get("follow_up", "") for option in reviewed.get("options", [])):
                return {"passed": False, "unsupported": [{"strategy": "safe",
                        "claim": "我下个月已经确定入职", "reason": "引用原话没有入职日期"}]}
            return {"passed": True, "unsupported": []}
        raise AssertionError(stage)

    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：最近怎么样？", "draft": ""}, {source["id"]}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    with pytest.raises(AppError) as error:
        await app.state.advisor.advise(cid, {"consent": True})

    assert error.value.code == "ADVICE_FACT_UNSUPPORTED"
