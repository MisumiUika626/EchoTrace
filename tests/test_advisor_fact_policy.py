"""The live advice request must tell the model how to handle unknown self facts."""

import json

from echotrace.app import create_app
import httpx
import pytest

from echotrace.util import AppError
from echotrace.advisor.advise import visible_message_ids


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
    assert "历史相对时间" in rendered

    review = app.state.llm.render("advise_fact_check", {"advice": {"options": []}})
    assert "历史相对时间" in review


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


def test_advice_prompts_allow_grounded_inference_without_fake_citations(tmp_path):
    app = create_app(tmp_path / "data")
    generation = app.state.llm.render("advise_top3", {"pasted_conversation": "对方：最近怎么样？"})
    review = app.state.llm.render("advise_fact_check", {"advice": {"options": []}})
    assert "evidence=[]" in generation
    assert "给出可操作的判断" in generation
    assert "证据不足" in review and "不自动否定" in review
    assert "evidence_dropped" in review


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


def test_recent_message_stable_id_is_allowed():
    context = {"recent_messages": [{"id": 42, "evidence_id": "m000300"}],
               "earlier_summary": [], "self_evidence": [], "rag": []}
    assert "m000300" in visible_message_ids(context)


async def test_advice_drops_unprovided_citations_but_keeps_valid_ones(app):
    def option(strategy, evidence):
        return {"strategy": strategy, "text": strategy, "why": "可能继续交流",
                "evidence": evidence, "predicted_reaction": "可能接话",
                "risk": {"level": "low", "detail": "不确定"}, "follow_up": "继续聊"}
    output = {"situation_read": "对方提问", "options": [
        option("safe", ["m000300", "m000156"]), option("warm", ["m000156"]),
        option("honest", [])], "avoid": [], "confidence_note": "有限"}
    app.state.llm.transport = httpx.MockTransport(lambda _: httpx.Response(200, json={
        "choices": [{"message": {"content": json.dumps(output, ensure_ascii=False)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}))
    result = await app.state.llm.call("advise_top3", {"recent_messages": [{"id": "m000300"}]}, {"m000300"})
    assert [item["evidence"] for item in result["options"]] == [["m000300"], [], []]
    assert [item["evidence_dropped"] for item in result["options"]] == [1, 1, 0]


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
                {"strategy": strategy, "claim": "我下个月入职了", "reason": "只看到录用通知，没有入职日期"}
                for strategy in ("safe", "warm", "honest")]}
        raise AssertionError(stage)

    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：工作怎么样？", "draft": ""}, {source["id"]}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    result = await app.state.advisor.advise(cid, {"consent": True})
    assert result["status"] == "ready"
    assert len(result["options"]) == 1
    assert result["options"][0]["strategy"] == "safe"
    assert result["options"][0]["ready_to_send"] is True
    assert "入职" not in result["options"][0]["text"]
    assert result["fact_review"]["method"] == "deterministic_fallback"
    assert [stage for stage, _ in calls][:2] == ["advise_top3", "advise_fact_check"]
    assert calls[1][1]["source_messages"][0]["text"] == source["text"]
    assert calls[1][1]["contact_name"] == app.state.db.one(
        "SELECT display_name FROM contacts WHERE id=?", (cid,))["display_name"]


def test_fact_review_fails_closed_when_summary_citation_is_missing(app, imported):
    cid, _ = imported
    output = {"options": [{"evidence": [12345]}]}
    context = {"summary_only": True, "recent_messages": [], "earlier_summary": []}

    with pytest.raises(AppError) as error:
        app.state.advisor.fact_sources(cid, output, context)

    assert error.value.code == "ADVICE_EVIDENCE_MISSING"


def test_fact_review_sees_uncited_messages_from_generation_context(app, imported):
    cid, _ = imported
    rows = app.state.db.rows(
        "SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id "
        "WHERE s.contact_id=? ORDER BY m.sequence LIMIT 2", (cid,))
    output = {"options": [{"evidence": [rows[0]["id"]]}]}
    context = {"summary_only": False, "recent_messages": [],
               "earlier_summary": [{"id": rows[1]["id"], "text": "摘要"}], "rag": []}

    sources = app.state.advisor.fact_sources(cid, output, context)

    assert {row["id"] for row in sources} == {rows[0]["id"], rows[1]["id"]}
    assert next(row for row in sources if row["id"] == rows[0]["id"])["text"] == rows[0]["text"]
    assert next(row for row in sources if row["id"] == rows[1]["id"])["text"] == "摘要"


async def test_advisor_keeps_valid_options_when_one_strategy_fails(app, imported, monkeypatch):
    cid, _ = imported
    source = app.state.db.one(
        "SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? LIMIT 1",
        (cid,))
    options = [{"strategy": strategy, "text": text, "why": "依据历史", "evidence": [source["id"]],
                "predicted_reaction": "可能接话", "risk": {"level": "low", "detail": "需核对"},
                "follow_up": "再聊一句"}
               for strategy, text in (("safe", "我下个月已经入职。"),
                                      ("warm", "你最近过得怎么样？"),
                                      ("honest", "我想先听听你的想法。"))]
    advice = {"situation_read": "对方问近况", "options": options, "avoid": [], "confidence_note": "依据有限"}
    calls = []

    async def fake_call(stage, context, allowed, **kwargs):
        calls.append(stage)
        if stage == "advise_top3":
            return advice
        if stage == "advise_fact_check":
            return {"passed": False, "unsupported": [
                {"strategy": "safe", "claim": "我下个月已经入职", "reason": "没有入职证据"}]}
        raise AssertionError(stage)

    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：最近怎么样？", "draft": ""}, {source["id"]}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    result = await app.state.advisor.advise(cid, {"consent": True})

    assert {option["strategy"] for option in result["options"]} == {"warm", "honest"}
    assert result["status"] == "ready"
    assert all(option["ready_to_send"] for option in result["options"])
    assert "safe" in result["fact_review"]["rejected_strategies"]
    assert app.state.db.one("SELECT COUNT(*) AS n FROM local_actions WHERE contact_id=? AND action='advice'", (cid,))["n"] == 1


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

    result = await app.state.advisor.advise(cid, {"consent": True})

    assert {option["strategy"] for option in result["options"]} == {"warm", "honest"}
    assert "safe" in result["fact_review"]["rejected_strategies"]


async def test_advisor_rechecks_one_rewritten_strategy(app, imported, monkeypatch):
    cid, _ = imported
    source = app.state.db.one(
        "SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? LIMIT 1",
        (cid,))
    def option(strategy, text):
        return {"strategy": strategy, "text": text, "why": "参考历史", "evidence": [source["id"]],
                "predicted_reaction": "可能回应", "risk": {"level": "low", "detail": "需核对"},
                "follow_up": "继续交流"}
    base = {"situation_read": "对方问近况", "options": [
        option("safe", "我下个月已经入职。"), option("warm", "最近怎么样？"),
        option("honest", "我想听听你的看法。")], "avoid": [], "confidence_note": "依据有限"}
    revised = {**base, "options": [option("safe", "这件事我还在考虑。"), *base["options"][1:]]}
    calls = []

    async def fake_call(stage, context, allowed, **kwargs):
        calls.append(stage)
        if stage == "advise_top3":
            return revised if context.get("review_feedback") else base
        if stage == "advise_fact_check":
            if "已经入职" in context["advice"]["options"][0]["text"]:
                return {"passed": False, "unsupported": [
                    {"strategy": "safe", "claim": "已经入职", "reason": "没有证据"}]}
            return {"passed": True, "unsupported": []}
        raise AssertionError(stage)

    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：最近怎么样？", "draft": ""}, {source["id"]}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    result = await app.state.advisor.advise(cid, {"consent": True})

    assert result["options"][0]["text"] == "这件事我还在考虑。"
    assert result["fact_review"]["rejected_strategies"] == []
    assert calls == ["advise_top3", "advise_fact_check", "advise_top3", "advise_fact_check"]


async def test_advisor_can_choose_local_polite_fallback_without_fact_review(app, imported, monkeypatch):
    cid, _ = imported
    source = app.state.db.one(
        "SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id "
        "WHERE s.contact_id=? LIMIT 1", (cid,))
    calls = []

    async def fake_call(stage, context, allowed, **kwargs):
        calls.append(stage)
        assert stage == "advise_top3"
        return {
            "situation_read": "现有聊天记录不足以形成个性化依据。",
            "options": [],
            "avoid": ["不要猜测对方意图"],
            "confidence_note": "建议改用通用礼貌承接。",
            "general_fallback": {
                "use": True,
                "scene": "care",
                "reason": "没有找到能支持个性化回复的适用证据。",
            },
        }

    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "them", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "self_evidence": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：今天有点累。", "draft": "",
        "clarification_answers": [],
    }, {source["id"]}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    expected = app.state.polite_library.suggest("对方：今天有点累。", scene="care", limit=3)
    result = await app.state.advisor.advise(cid, {"consent": True})

    assert calls == ["advise_top3"]
    assert [item["text"] for item in result["options"]][:len(expected["candidates"])] == [
        item["text"] for item in expected["candidates"]]
    assert {item["strategy"] for item in result["options"]} == {"safe", "warm", "honest"}
    assert all(item["evidence"] == [] for item in result["options"])
    assert result["advice_basis"] == "general_fallback"
    assert "不完全由聊天记录得出" in result["basis_notice"]
    assert result["fact_review"]["method"] == "general_polite_library"
    assert result["general_fallback"]["reason"]


def test_advice_schema_accepts_explicit_general_fallback_without_options():
    from echotrace.llm.schemas import Advice

    advice = Advice.model_validate({
        "situation_read": "证据不足",
        "options": [],
        "avoid": [],
        "confidence_note": "使用通用承接",
        "general_fallback": {"use": True, "scene": "respond_share", "reason": "无适用证据"},
    })

    assert advice.general_fallback.use is True


def test_advice_schema_rejects_evidence_free_personalized_options():
    import pytest
    from pydantic import ValidationError
    from echotrace.llm.schemas import Advice

    option = lambda strategy, text: {"strategy": strategy, "text": text, "why": "通用表达",
        "evidence": [], "predicted_reaction": "可能回复", "risk": {"level": "low", "detail": "低"},
        "follow_up": "继续聊"}
    with pytest.raises(ValidationError):
        Advice.model_validate({"situation_read": "证据不足", "options": [
            option("safe", "好的"), option("warm", "谢谢分享"), option("honest", "我明白了")],
            "avoid": [], "confidence_note": "", "general_fallback": {"use": False}})


async def test_general_fallback_safety_checks_recent_chat_not_only_draft(app, imported, monkeypatch):
    cid, _ = imported
    async def fake_call(stage, context, allowed, **kwargs):
        return {"situation_read": "证据不足", "options": [], "avoid": [], "confidence_note": "",
                "general_fallback": {"use": True, "scene": "agree_view", "reason": "没有适用证据"}}
    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": 1, "sender": "them", "text": "我准备停药，你觉得对吧？"}],
        "earlier_summary": [], "rag": [], "self_evidence": [], "skill": "", "radar": [],
        "pasted_conversation": "", "draft": "怎么回", "clarification_answers": [],
    }, {1}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    result = await app.state.advisor.advise(cid, {"consent": True})

    assert all("有道理" not in option["text"] for option in result["options"])
    assert result["general_fallback"]["scene"] == "agree_view"


async def test_fact_repair_may_switch_to_general_fallback(app, imported, monkeypatch):
    cid, _ = imported
    source = app.state.db.one("SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? LIMIT 1", (cid,))
    def option(strategy, text):
        return {"strategy": strategy, "text": text, "why": "参考历史", "evidence": [source["id"]],
                "predicted_reaction": "可能回应", "risk": {"level": "low", "detail": "低"}, "follow_up": "继续聊"}
    base = {"situation_read": "询问近况", "options": [option("safe", "已入职"), option("warm", "还好吗"), option("honest", "想听听")],
            "avoid": [], "confidence_note": "", "general_fallback": {"use": False}}
    calls = []
    async def fake_call(stage, context, allowed, **kwargs):
        calls.append(stage)
        if stage == "advise_top3" and context.get("review_feedback"):
            return {"situation_read": "证据不足", "options": [], "avoid": [], "confidence_note": "",
                    "general_fallback": {"use": True, "scene": "respond_share", "reason": "修复后仍无依据"}}
        if stage == "advise_top3": return base
        return {"passed": False, "unsupported": [{"strategy": "safe", "claim": "已入职", "reason": "无依据"}]}
    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "self_evidence": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：最近好吗", "draft": "", "clarification_answers": [],
    }, {source["id"]}))
    monkeypatch.setattr(app.state.llm, "call", fake_call)

    result = await app.state.advisor.advise(cid, {"consent": True})

    assert result["advice_basis"] == "general_fallback"
    assert result["fact_review"]["method"] == "general_polite_library"
