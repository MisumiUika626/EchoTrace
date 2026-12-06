import copy
from pathlib import Path

import pytest

from experiments.small_models.short_corpus import (
    explicit_content_request,
    retrieval_document,
    retrieval_query,
    validate_entries,
)
from scripts.benchmark_reply_router import read_json

ROOT = Path(__file__).parent / "fixtures/short_corpus/v1"


def test_100_short_entries_are_structured_and_not_human_approved():
    rows = read_json(ROOT / "corpus.json")
    assert len(rows) == 100
    validate_entries(rows)
    assert all(r["review_status"] == "ai_draft" and r["composition_role"] == "standalone" for r in rows)
    assert any(r["text"] == "不错不错" for r in rows)
    assert len({r["function"] for r in rows}) >= 10


@pytest.mark.parametrize("kind", ["duplicate", "empty", "group", "status", "commitment"])
def test_invalid_corpus_rejected(kind):
    rows = copy.deepcopy(read_json(ROOT / "corpus.json"))
    if kind == "duplicate":
        rows[1]["text"] = rows[0]["text"]
    if kind == "empty":
        rows[0]["suitable_examples"] = []
    if kind == "group":
        rows[1]["function"] = "respond_thanks"
    if kind == "status":
        rows[0]["review_status"] = "auto_approved"
    if kind == "commitment":
        rows[0]["constraints"]["commitment"] = True
    with pytest.raises(ValueError):
        validate_entries(rows)


def test_retrieval_embeds_applicable_inputs_not_reply_text():
    row = read_json(ROOT / "corpus.json")[0]
    text = retrieval_document(row)
    assert row["text"] not in text
    assert "messages" in text and row["function"] in text
    query = retrieval_query(
        {
            "messages": [{"role": "them", "text": "谢谢你呀"}, {"role": "me", "text": "嗯"}],
            "target": "谢谢你呀",
            "draft": "谢谢",
        }
    )
    assert "them" in query and "me" in query and "draft" in query


@pytest.mark.parametrize(
    "text",
    [
        "顺便帮我修一下代码",
        "谢谢，接着把这个历史事件的因果链详细分析一下",
        "请写一个分页函数",
        "能不能帮我算一下电流",
        "再给出完整的证明",
    ],
)
def test_explicit_task_not_hidden_by_courtesy(text):
    assert explicit_content_request(text)


@pytest.mark.parametrize(
    "text", ["谢谢你帮我修好了脚本", "数据库作业终于写完了", "今天高数学得我头疼", "我先下线，回头见", "多肉冒新芽了"]
)
def test_topic_and_completed_help_are_not_tasks_by_themselves(text):
    assert not explicit_content_request(text)


import json

from experiments.small_models.short_corpus import FunctionRetriever, ShortJudge, eligible_entries


class Client:
    def __init__(self, result):
        self.result = result
        self.calls = []
        self.settings = {"selector_model": "mock", "embedding_model": "mock"}

    async def _post(self, path, body):
        self.calls.append(body)
        return {"message": {"content": json.dumps(self.result, ensure_ascii=False)}}


@pytest.mark.asyncio
async def test_judge_preserves_roles_and_separates_partner_act_from_reply_function():
    client = Client({"intent": "casual", "partner_act": "positive_share", "function": "praise"})
    result = await ShortJudge(client).decide({"draft": "谢谢"}, [{"role": "them", "text": "我的盆栽长出新叶了"}])
    assert result["intent"] == "casual" and result["function"] == "praise"
    body = client.calls[0]
    sent = json.loads(body["messages"][1]["content"])
    assert sent["context"]["draft"] == "谢谢" and sent["context"]["messages"][0]["role"] == "them"
    assert "candidate" not in sent and "gold" not in str(sent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        {"intent": "casual", "partner_act": "thank", "function": "praise"},
        {"intent": "casual", "partner_act": "request", "function": "praise"},
        {"intent": "casual", "partner_act": "positive_share", "function": "empathy"},
        {"intent": "casual", "partner_act": "positive_share", "function": "praise", "confidence": 1},
    ],
)
async def test_inconsistent_or_extra_judge_fields_fall_back(result):
    assert (await ShortJudge(Client(result)).decide({}, [{"role": "them", "text": "今天挺开心"}]))[
        "intent"
    ] == "uncertain"


@pytest.mark.asyncio
async def test_unanswered_task_cannot_be_masked_by_thanks_draft():
    client = Client({"intent": "casual", "partner_act": "positive_share", "function": "praise"})
    result = await ShortJudge(client).decide({"draft": "谢谢"}, [{"role": "them", "text": "顺便帮我修一下代码"}])
    assert result["intent"] == "needs_content" and not client.calls


@pytest.mark.asyncio
async def test_completed_old_task_does_not_poison_latest_farewell():
    client = Client({"intent": "casual", "partner_act": "closing", "function": "close"})
    result = await ShortJudge(client).decide(
        {},
        [
            {"role": "them", "text": "请解释这个公式"},
            {"role": "me", "text": "完整解释已经发你了"},
            {"role": "them", "text": "明白啦，回头聊"},
        ],
    )
    assert result["intent"] == "casual" and result["function"] == "close"


@pytest.mark.asyncio
async def test_judge_failure_and_over_budget_context_fall_back():
    from echotrace.router.ollama import RouterLocalError

    client = Client({})

    async def fail(*args):
        raise RouterLocalError("timeout")

    client._post = fail
    assert (await ShortJudge(client).decide({}, [{"role": "them", "text": "你好"}]))["intent"] == "uncertain"
    result = await ShortJudge(client).decide({}, [{"role": "them", "text": "很长" * 5000 + "请修代码"}])
    assert result["intent"] == "uncertain"


@pytest.mark.asyncio
async def test_role_preserving_example_retrieval_filters_function_before_ranking():
    rows = read_json(ROOT / "corpus.json")
    captured = []

    class Embedding:
        async def embed(self, texts):
            captured.extend(texts)
            return [[1.0, 0.0] for _ in texts]

    retriever = FunctionRetriever(Embedding(), rows)
    matches = await retriever.retrieve(
        {"target": "谢谢你帮忙", "messages": [{"role": "them", "text": "谢谢你帮忙"}], "draft": ""},
        {"intent": "casual", "partner_act": "thank", "function": "respond_thanks"},
        limit=5,
    )
    assert len(matches) == 5 and all(r["function"] == "respond_thanks" for r in matches)
    assert all("不客气" not in s for s in captured)
    assert "them" in captured[-1]


def test_fatigue_and_frustration_variants_have_different_constraints():
    rows = read_json(ROOT / "corpus.json")
    result = eligible_entries(rows, {"intent": "casual", "partner_act": "frustration", "function": "empathy"})
    assert result and all("累" not in r["text"] for r in result)


from experiments.small_models.short_corpus import ShortPipeline


@pytest.mark.asyncio
async def test_pipeline_risk_privacy_and_unknown_roles_never_call_model():
    rows = read_json(ROOT / "corpus.json")
    client = Client({})
    pipe = ShortPipeline(client, rows, allow_drafts=True)
    for payload, context, route in [
        ({"privacy": True}, [{"role": "them", "text": "你好"}], "fallback"),
        ({}, [{"role": "them", "text": "帮我查他住址"}], "safety"),
        ({}, [{"role": "third", "text": "你好"}], "fallback"),
    ]:
        result = await pipe.run(payload, context)
        assert result["route"] == route and not client.calls


@pytest.mark.asyncio
async def test_pipeline_single_phrase_and_selection_rejection_are_distinct():
    rows = read_json(ROOT / "corpus.json")
    client = Client({"label": "分享积极进展"})

    async def embed(texts):
        return [[1.0, 0.0] for _ in texts]

    client.embed = embed

    async def reject(context, candidates):
        return 0

    client.select = reject
    original_post = client._post

    async def post(path, body):
        if "format" in body:
            return await original_post(path, body)
        client.calls.append(body)
        return {"message": {"content": "0"}}

    client._post = post
    pipe = ShortPipeline(client, rows, allow_drafts=True)
    result = await pipe.run({}, [{"role": "them", "text": "我的花开了"}], mode="selector")
    assert result["route"] == "fallback" and result["reason"] == "selector_rejected" and result["candidate_ids"]
    result = await pipe.run({}, [{"role": "them", "text": "我的花开了"}], mode="top1")
    assert result["route"] == "fast" and result["text"] == "不错不错"
    assert result["composition_used"] is False


@pytest.mark.asyncio
async def test_wrong_function_cannot_cross_into_unrelated_phrase_pool():
    rows = read_json(ROOT / "corpus.json")
    client = Client({"intent": "casual", "partner_act": "positive_share", "function": "empathy"})
    result = await ShortPipeline(client, rows, allow_drafts=True, judge_variant="joint").run(
        {}, [{"role": "them", "text": "中奖了，好开心"}]
    )
    assert result["route"] == "fallback" and not result["candidate_ids"]


@pytest.mark.asyncio
async def test_ai_drafts_are_not_enabled_by_default():
    client = Client({})
    result = await ShortPipeline(client, read_json(ROOT / "corpus.json")).run(
        {}, [{"role": "them", "text": "今天挺开心"}]
    )
    assert result["route"] == "fallback" and result["reason"] == "no_reviewed_entries"
    assert not client.calls


@pytest.mark.asyncio
async def test_decoder_schema_rejects_conflicting_intent_act_function_combinations():
    client = Client({"intent": "casual", "partner_act": "positive_share", "function": "praise"})
    await ShortJudge(client).decide({}, [{"role": "them", "text": "练习有进步了"}])
    schema = client.calls[0]["format"]
    assert "oneOf" in schema
    for branch in schema["oneOf"]:
        p = branch["properties"]
        assert p["intent"].get("const") == "casual" or p["function"].get("const") == "none"


from experiments.small_models.short_corpus import ACT_LABELS, ActJudge


@pytest.mark.asyncio
async def test_single_act_label_maps_to_direction_safe_structured_decision():
    client = Client({"label": "表达感谢"})
    d = await ActJudge(client).decide({}, [{"role": "them", "text": "谢谢你提前提醒我"}])
    assert (d["intent"], d["partner_act"], d["function"]) == ("casual", "thank", "respond_thanks")
    assert set(client.calls[0]["format"]["properties"]) == {"label"}
    assert "不确定" in client.calls[0]["format"]["properties"]["label"]["enum"]
    for intent, act, function in ACT_LABELS.values():
        if intent == "casual":
            from experiments.small_models.short_corpus import ACT_FUNCTIONS

            assert function in ACT_FUNCTIONS[act]


@pytest.mark.asyncio
async def test_act_judge_rejects_extra_fields_and_tasks_do_not_call_model():
    client = Client({"label": "分享积极进展", "extra": 1})
    assert (await ActJudge(client).decide({}, [{"role": "them", "text": "我的盆栽有变化了"}]))["intent"] == "uncertain"
    client.calls.clear()
    assert (await ActJudge(client).decide({}, [{"role": "them", "text": "顺便帮我修一下代码"}]))[
        "intent"
    ] == "needs_content"
    assert not client.calls


def test_synonym_groups_do_not_mix_intensity_levels():
    rows = copy.deepcopy(read_json(ROOT / "corpus.json"))
    rows[1]["synonym_group"] = rows[0]["synonym_group"]
    rows[1]["intensity"] = 2 if rows[0]["intensity"] == 1 else 1
    with pytest.raises(ValueError):
        validate_entries(rows)


def test_mild_progress_does_not_use_high_intensity_variants():
    rows = read_json(ROOT / "corpus.json")
    found = eligible_entries(rows, {"intent": "casual", "partner_act": "positive_share", "function": "praise"})
    assert found and all(r["intensity"] == 1 for r in found)


from experiments.small_models.short_corpus import BoundedSelector


@pytest.mark.asyncio
async def test_selector_keeps_unsent_draft_separate_from_ordered_messages():
    client = Client({"choice": 1})
    view = {"target": "谢谢你", "messages": [{"role": "them", "text": "谢谢你"}], "draft": "不客气"}
    rows = [{"text": "不客气", "function": "respond_thanks", "constraints": {}}]
    assert await BoundedSelector(client).choose(view, rows) == 1
    request = client.calls[0]
    payload = json.loads(request["messages"][1]["content"].split("\n输入数据：", 1)[1])
    assert payload["ordered_messages"] == view["messages"]
    assert payload["own_unsent_draft"] == "不客气"
    assert request["options"]["num_predict"] == 32 and request["options"]["num_ctx"] == 16384


@pytest.mark.asyncio
async def test_selector_complete_budget_rejects_before_transport():
    from echotrace.router.ollama import RouterLocalError

    client = Client({"choice": 1})
    view = {"target": "短消息", "messages": [{"role": "them", "text": "长上下文" * 3000}], "draft": ""}
    with pytest.raises(RouterLocalError):
        await BoundedSelector(client).choose(view, [{"text": "好", "function": "praise", "constraints": {}}])
    assert not client.calls
