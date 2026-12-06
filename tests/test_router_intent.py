import json

import pytest

from experiments.small_models.intent import (
    LocalIntentAdjudicator,
    SemanticIntentRouter,
    prepare_context,
    score_vectors,
    threshold_decision,
)
from echotrace.router.ollama import RouterLocalError

REFS = [
    {"id": "r1", "gold_intent": "casual", "text": "日常分享"},
    {"id": "r2", "gold_intent": "needs_content", "text": "解释公式"},
]


def test_cosine_top_one_margin_and_diagnostics():
    scores, top = score_vectors([1, 0], [[2, 0], [0, 3]], REFS)
    assert scores == {"casual": 1.0, "needs_content": 0.0}
    assert top["casual"][0]["id"] == "r1"
    assert threshold_decision(scores, 0.5, 0.1) == "casual"
    assert threshold_decision({"casual": 0.8, "needs_content": 0.79}, 0.5, 0.1) == "uncertain"
    assert threshold_decision({"casual": 0.2, "needs_content": 0.1}, 0.5, 0.05) == "uncertain"


@pytest.mark.parametrize("vectors", [[[0, 0], [1, 0]], [[1], [1, 0]], [[float("nan"), 0], [1, 0]]])
def test_bad_vectors_fail_closed(vectors):
    with pytest.raises(RouterLocalError):
        score_vectors([1, 0], vectors, REFS)


def test_explicit_paste_target_and_draft_not_partner():
    view = prepare_context({"draft": "谢谢", "recent_text": "对方：请解出这个方程\n我：我看看"}, [])
    assert view["target"] == "请解出这个方程"
    assert view["draft"] == "谢谢"
    assert view["messages"][0]["role"] == "them"
    assert prepare_context({"draft": "谢谢"}, []) is None
    assert prepare_context({"recent_text": "没有角色\n另一行"}, []) is None
    assert prepare_context({}, [{"role": "them", "text": "晚点见"}])["target"] == "晚点见"
    assert prepare_context({"recent_text": "对方：" + ("长" * 13000)}, []) is None


class Client:
    def __init__(self, content):
        self.settings = {"selector_model": "mock"}
        self.content = content
        self.calls = []

    async def _post(self, path, body):
        self.calls.append(body)
        return {"message": {"content": self.content}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,label",
    [
        ('{"intent":"casual"}', "casual"),
        ('{"intent":"needs_content"}', "needs_content"),
        ('{"intent":"casual","confidence":1}', "uncertain"),
        ("casual", "uncertain"),
        ('{"intent":true}', "uncertain"),
    ],
)
async def test_single_structured_adjudication_and_no_scoring_data(content, label):
    client = Client(content)
    result = await LocalIntentAdjudicator(client).decide(
        {"target": "问候", "messages": [], "draft": ""}, {"casual": REFS[:1] * 4, "needs_content": REFS[1:] * 4}
    )
    assert result.label == label
    assert len(client.calls) == 1
    sent = json.dumps(client.calls, ensure_ascii=False)
    assert "annotation_reason" not in sent and "gold_intent" not in sent and "候选回复" not in sent
    assert client.calls[0]["options"]["num_predict"] == 32
    assert len(json.loads(client.calls[0]["messages"][1]["content"])["examples"]["casual"]) == 3


@pytest.mark.asyncio
async def test_adjudicator_transport_failure_is_uncertain():
    client = Client("")

    async def fail(*args):
        raise RouterLocalError("timeout")

    client._post = fail
    assert (await LocalIntentAdjudicator(client).decide({"target": "你好"}, {})).label == "uncertain"


@pytest.mark.asyncio
async def test_semantic_router_embeds_only_reference_and_input():
    class Embed:
        async def embed(self, texts):
            assert all("SECRET_LABEL_REASON" not in t for t in texts)
            return [[1, 0] if "分享" in t else [0, 1] for t in texts]

    refs = [dict(REFS[0], annotation_reason="SECRET_LABEL_REASON"), REFS[1]]
    router = SemanticIntentRouter(Embed(), refs, {"score_threshold": 0.5, "margin_threshold": 0.1})
    d = await router.decide({}, [{"role": "them", "text": "分享"}])
    assert d.label == "casual"
    assert d.scores["casual"] == 1


def test_context_budget_counts_serialized_target_and_utf8_bytes():
    assert prepare_context({}, [{"role": "them", "text": "随便闲聊" * 900 + "请计算积分"}]) is None


@pytest.mark.asyncio
async def test_adjudication_budget_includes_all_reference_examples():
    client = Client('{"intent":"casual"}')
    result = await LocalIntentAdjudicator(client).decide({"target": "你好"}, {"casual": [{"text": "例子" * 5000}]})
    assert result.label == "uncertain" and result.reason == "adjudication_over_budget"
    assert client.calls == []
