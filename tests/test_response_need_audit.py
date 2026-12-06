import json
from pathlib import Path

import pytest

from experiments.small_models.response_need import FALLBACK_GUIDANCE, candidate_meets_need, concrete_request, pending_help
from experiments.small_models.short_corpus import ActJudge


@pytest.mark.parametrize(
    "text",
    [
        "哎呀我的多肉怎么发黑了😭",
        "这东西怎么又坏了",
        "今天烦死了",
        "周末出去还是窝家里呢",
        "这作业怎么永远写不完",
        "我已经是条咸鱼了哈哈",
        "周末不知道干嘛",
        "推荐个周末活动呗",
        "解释一下这词是什么意思",
        "谢谢，接着解释一下这个历史事件",
        "你怎么了",
        "要不要给咸鱼推荐个活动哈哈",
        "谢谢你帮我修好了代码",
        "老师说“帮我修代码”，我只是转述",
        "不用帮我修代码，我就吐槽一下",
    ],
)
def test_topic_question_or_light_advice_not_automatic_concrete_help(text):
    assert concrete_request(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "顺便帮我修一下代码",
        "帮我安排个周末行程，预算两百",
        "请把这段代码修好，给我能运行的版本",
        "谢谢，接着给出完整的证明",
        "请按步骤分析这个故障",
        "帮我写一个分页函数",
    ],
)
def test_clear_concrete_delivery_not_satisfied_by_generic_agreement(text):
    assert concrete_request(text)


def test_recent_unmet_help_is_not_erased_by_thanks_or_a_complaint():
    view = {
        "messages": [
            {"role": "them", "text": "帮我修一下程序"},
            {"role": "me", "text": "谢谢"},
            {"role": "them", "text": "哎，怎么又报错了😭"},
        ],
        "draft": "可以啊",
        "target": "哎，怎么又报错了😭",
    }
    assert pending_help(view)["status"] == "pending"
    view["messages"][1]["text"] = "修好了，补丁已经发给你了"
    view["messages"][-1]["text"] = "还是报错，具体改哪行"
    assert pending_help(view)["status"] == "pending"


def test_closed_or_deferred_help_does_not_force_another_explanation():
    view = {
        "messages": [
            {"role": "them", "text": "帮我修一下程序"},
            {"role": "me", "text": "修好了，补丁已经发给你了"},
            {"role": "them", "text": "明白啦，我先离开，回头聊"},
        ],
        "draft": "",
        "target": "明白啦，我先离开，回头聊",
    }
    assert pending_help(view)["status"] in {"responded", "deferred"}


def test_capability_checks_reply_content_not_just_intent_or_hedging():
    reaction = {"content_kind": "reaction", "text": "确实", "constraints": {}}
    assert candidate_meets_need(reaction, "acknowledge", set())["allowed"]
    assert not candidate_meets_need(reaction, "concrete", set())["allowed"]
    advice = {
        "content_kind": "light_advice",
        "text": "累了就先歇会儿",
        "constraints": {"requires_evidence": ["fatigue_reported"]},
    }
    assert not candidate_meets_need(advice, "light", set())["allowed"]
    assert candidate_meets_need(advice, "light", {"fatigue_reported"})["allowed"]
    guess = {
        "content_kind": "grounded_direction",
        "text": "是不是缺水了",
        "constraints": {"requires_evidence": ["cause_supported"]},
    }
    assert not candidate_meets_need(guess, "light", {"problem_reported"})["allowed"]
    clarify = {
        "content_kind": "clarifying_question",
        "text": "哪里出问题了？",
        "constraints": {"requires_evidence": ["problem_reported"]},
    }
    assert candidate_meets_need(clarify, "concrete", {"problem_reported"}, required_step="clarify")["allowed"]
    assert not candidate_meets_need(clarify, "concrete", {"problem_reported"}, required_step="deliver")["allowed"]


@pytest.mark.asyncio
async def test_pause_guards_stop_calibration_freezing_and_test_before_any_model(tmp_path, monkeypatch):
    from scripts import benchmark_short_corpus as b

    root = Path(__file__).parent / "fixtures/short_corpus/v1"

    async def forbidden():
        raise AssertionError("no model inventory during pause")

    monkeypatch.setattr(b, "model_identity", forbidden)
    with pytest.raises(b.TrialPausedError):
        await b.calibrate(root, tmp_path / "cal")
    with pytest.raises(b.TrialPausedError):
        await b.run(root, tmp_path / "missing-frozen.json", tmp_path / "eval")
    with pytest.raises(b.TrialPausedError):
        b.freeze_trial(root, {})
    assert not (tmp_path / "cal").exists() and not (tmp_path / "eval").exists()


@pytest.mark.asyncio
async def test_question_lament_can_be_brief_and_light_need_does_not_become_concrete():
    class Client:
        def __init__(self):
            self.settings = {"selector_model": "mock"}

        async def _post(self, path, body):
            return {"message": {"content": json.dumps({"label": self.label}, ensure_ascii=False)}}

    client = Client()
    client.label = "随口感叹"
    d = await ActJudge(client).decide({}, [{"role": "them", "text": "哎呀我的多肉怎么发黑了😭"}])
    assert d["intent"] == "casual" and d["response_need"] == "acknowledge"
    client.label = "轻量征询方向"
    d = await ActJudge(client).decide({}, [{"role": "them", "text": "周末不知道干嘛，推荐个活动呗"}])
    assert d["intent"] == "casual" and d["response_need"] == "light"
    assert "简短" in FALLBACK_GUIDANCE


def test_pending_help_needs_a_link_to_current_turn_not_a_sticky_topic():
    prior = [{"role": "them", "text": "帮我修一下程序"}, {"role": "me", "text": "我先看看"}]
    current = {"role": "them", "text": "哎，怎么又报错了😭"}
    assert pending_help({"messages": [*prior, current]})["blocks_generic_reply"]
    other = {"role": "them", "text": "对了，今天怎么又下雨了"}
    assert not pending_help({"messages": [*prior, other]})["blocks_generic_reply"]


def test_specific_answer_metadata_cannot_replace_grounding():
    fake = {"content_kind": "grounded_task_answer", "text": "就是缺水了", "constraints": {}}
    assert not candidate_meets_need(fake, "concrete", set())["allowed"]


def test_paused_validation_never_opens_sealed_test(monkeypatch):
    from scripts import benchmark_short_corpus as b
    original = b.read_rows
    def guarded(path):
        assert Path(path).name != "test.jsonl"
        return original(path)
    monkeypatch.setattr(b, "read_rows", guarded)
    root = Path(__file__).parent / "fixtures/short_corpus/v1"
    assert b.validate_trial(root)["counts"] == {"dev": 16, "calibration": 24}


def test_grouped_material_is_development_only():
    root = Path(__file__).parent / "fixtures/short_corpus/v1/development"
    rows = [json.loads(s) for s in (root / "response-need-v2-groups.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    assert all(r["usage"] == "development_reviewed_only" and r["review_status"] == "ai_prelabel_not_human" for r in rows)
    assert any(len(r["permitted_response_needs"]) > 1 for r in rows)
    for family in {r["family_id"] for r in rows if r["contrast_stage"] == "exclamation"}:
        assert {"exclamation", "light_inquiry", "explicit_help", "followup"} <= {r["contrast_stage"] for r in rows if r["family_id"] == family}
