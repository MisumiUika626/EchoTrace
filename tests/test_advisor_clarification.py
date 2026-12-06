import pytest

from echotrace.api.routes import AdviceInput
from echotrace.util import AppError


@pytest.mark.parametrize("answers,status,label", [([], "needs_input", "【待填写：书名】"),
                                                 ([""], "needs_input", "【书名】"),
                                                 (["", ""], "draft", "【待填写：书名】")])
async def test_placeholder_requires_at_most_two_clarifications(app, imported, monkeypatch, answers, status, label):
    cid, _ = imported
    source = app.state.db.one("SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? LIMIT 1", (cid,))
    option = {"strategy": "safe", "text": f"我喜欢{label}。", "why": "待确认",
              "evidence": [source["id"]], "predicted_reaction": "可能继续聊",
              "risk": {"level": "low", "detail": "待确认"}, "follow_up": "继续聊"}
    advice = {"situation_read": "问书", "options": [option], "avoid": [], "confidence_note": "依据有限"}
    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "self_evidence": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：你喜欢哪本书？", "draft": ""}, {source["id"]}))

    async def fake_call(stage, *_args, **_kwargs):
        return advice if stage == "advise_top3" else {"passed": True, "unsupported": []}

    monkeypatch.setattr(app.state.llm, "call", fake_call)
    result = await app.state.advisor.advise(cid, {"consent": True, "clarification_answers": answers})
    assert result["status"] == status
    if status == "draft":
        assert result["options"][0]["ready_to_send"] is False
    else:
        assert result["question"] and result["options"] == []


def test_advice_input_limits_clarification_rounds():
    with pytest.raises(ValueError):
        AdviceInput(clarification_answers=["a", "b", "c"])


async def test_failed_fact_review_without_issues_never_marks_ready(app, imported, monkeypatch):
    cid, _ = imported
    source = app.state.db.one("SELECT m.id,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? LIMIT 1", (cid,))
    advice = {"situation_read": "近况", "options": [{"strategy": "safe", "text": "我已经入职。",
        "why": "历史", "evidence": [source["id"]], "predicted_reaction": "可能回应",
        "risk": {"level": "low", "detail": "需核对"}, "follow_up": "再聊"}],
        "avoid": [], "confidence_note": "有限"}
    monkeypatch.setattr(app.state.advisor, "context", lambda *_: ({
        "recent_messages": [{"id": source["id"], "sender": "me", "text": source["text"]}],
        "earlier_summary": [], "rag": [], "self_evidence": [], "skill": "", "radar": [],
        "pasted_conversation": "对方：最近怎么样？", "draft": ""}, {source["id"]}))
    async def fake_call(stage, *_args, **_kwargs):
        return advice if stage == "advise_top3" else {"passed": False, "unsupported": []}
    monkeypatch.setattr(app.state.llm, "call", fake_call)
    with pytest.raises(AppError) as error:
        await app.state.advisor.advise(cid, {"consent": True})
    assert error.value.code == "ADVICE_FACT_UNSUPPORTED"
