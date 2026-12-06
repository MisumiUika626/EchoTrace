import asyncio
import json

import httpx
import pytest

from echotrace.config import Config
from echotrace.db import Database
from echotrace.router.ollama import OllamaClient, RouterLocalError
from echotrace.router.retriever import PoliteRetriever
from echotrace.polite_library import PoliteLibrary
from echotrace.llm.usage import collect_usage, record_cloud_call, record_provider_usage
from echotrace.util import AppError


def router_settings(tmp_path):
    config = Config(Database(tmp_path / "data"))
    return config, config.get_offline()["router"]


def test_router_defaults_and_loopback_validation(tmp_path, monkeypatch):
    config, settings = router_settings(tmp_path)

    assert settings == {
        "enabled": True,
        "q1_enabled": False,
        "base_url": "http://127.0.0.1:11434",
        "selector_model": "qwen3:0.6b",
        "embedding_model": "nomic-embed-text",
        "timeout": 8,
        "recent_messages": 6,
        "input_cost_per_million": None,
        "output_cost_per_million": None,
    }

    with pytest.raises(AppError) as error:
        config.update({"router": {"base_url": "https://example.com"}})
    assert error.value.code == "LOCAL_ONLY"

    monkeypatch.setenv("ECHOTRACE_DOCKER", "1")
    updated = config.update({"router": {"base_url": "http://host.docker.internal:11434"}})
    assert updated["router"]["base_url"] == "http://host.docker.internal:11434"

    with pytest.raises(Exception):
        config.update({"router": {"enabled": "false"}})
    with pytest.raises(Exception):
        config.update({"router": {"input_cost_per_million": "1.5"}})
    with pytest.raises(AppError) as cloud_error:
        config.update({"router": {"selector_model": "qwen3:235b-cloud"}})
    assert cloud_error.value.code == "LOCAL_ONLY"


@pytest.mark.asyncio
async def test_ollama_embed_batches_inputs_and_chat_disables_thinking(tmp_path):
    _config, settings = router_settings(tmp_path)
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append((request.url.path, payload))
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"model": settings["embedding_model"],
                                             "embeddings": [[1.0, 0.0], [0.0, 1.0]]})
        return httpx.Response(200, json={"model": settings["selector_model"],
                                         "message": {"role": "assistant", "content": "2"},
                                         "done": True})

    client = OllamaClient(settings, transport=httpx.MockTransport(handler))
    vectors = await client.embed(["场景：感谢", "场景：关心"])
    choice = await client.select(
        [{"role": "them", "text": "谢谢你提醒我"}],
        [
            {"id": 10, "scene": "thank", "text": "不用客气。", "reminder": "回应感谢"},
            {"id": 11, "scene": "thank", "text": "收到啦。", "reminder": "回应提醒"},
        ],
    )

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert choice == 2
    assert requests[0] == ("/api/embed", {
        "model": "nomic-embed-text", "input": ["场景：感谢", "场景：关心"], "truncate": False
    })
    chat = requests[1]
    assert chat[0] == "/api/chat"
    assert chat[1]["model"] == "qwen3:0.6b"
    assert chat[1]["stream"] is False
    assert chat[1]["think"] is False
    assert chat[1]["options"] == {"temperature": 0}
    sent = chat[1]["messages"]
    assert len(sent) == 2
    assert "谢谢你提醒我" in sent[1]["content"]
    assert "不用客气" in sent[1]["content"]
    assert "人物画像" not in sent[1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["6", "候选2", "```json\n{\"choice\": 1}\n```", "{\"choice\": -1}",
                                      "{\"choice\": 1.9}", "{\"choice\": \"1\"}"])
async def test_selector_rejects_malformed_or_out_of_range_output_without_leaking(content):
    settings = {
        "base_url": "http://127.0.0.1:11434", "selector_model": "qwen3:0.6b",
        "embedding_model": "nomic-embed-text", "timeout": 8,
    }

    def handler(_request):
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}, "done": True})

    client = OllamaClient(settings, transport=httpx.MockTransport(handler))
    with pytest.raises(RouterLocalError) as error:
        await client.select([], [{"id": index, "scene": "thank", "text": str(index), "reminder": "r"}
                                 for index in range(1, 6)])
    assert content not in str(error.value)


@pytest.mark.asyncio
async def test_selector_accepts_json_choice_zero():
    settings = {
        "base_url": "http://127.0.0.1:11434", "selector_model": "qwen3:0.6b",
        "embedding_model": "nomic-embed-text", "timeout": 8,
    }

    def handler(_request):
        return httpx.Response(200, json={"message": {"role": "assistant", "content": '{"choice": 0}'},
                                         "done": True})

    client = OllamaClient(settings, transport=httpx.MockTransport(handler))
    assert await client.select([], [{"id": 1, "scene": "thank", "text": "谢谢", "reminder": "r"}]) == 0


class FakeEmbeddingClient:
    def __init__(self, model="fake-embed"):
        self.settings = {"embedding_model": model}
        self.calls = []

    async def embed(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            if "当前场景：thank" in text or "场景：thank" in text:
                vectors.append([1.0, 0.0])
            elif "当前场景：care" in text or "场景：care" in text:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        return vectors


@pytest.mark.asyncio
async def test_retriever_ranks_by_trigger_scene_and_persists_corpus_embeddings(tmp_path):
    db = Database(tmp_path / "data")
    library = PoliteLibrary(db)
    ollama = FakeEmbeddingClient()
    retriever = PoliteRetriever(db, library, ollama)

    first = await retriever.retrieve("谢谢你提醒我", [{"role": "them", "text": "记得带伞"}], limit=5)
    first_call = ollama.calls[0]
    assert len(first) == 5
    assert [item["scene"] for item in first[:2]] == ["thank", "thank"]
    assert any("场景：thank" in text and "使用提醒：" in text and "回复：" in text for text in first_call)
    cached_rows = db.rows("SELECT * FROM polite_embeddings")
    assert len(cached_rows) == len(library.list_entries(enabled=True))

    second = await retriever.retrieve("谢谢你提醒我", [], limit=5)
    assert [item["id"] for item in second] == [item["id"] for item in first]
    assert len(ollama.calls[-1]) == 1
    assert "当前场景：thank" in ollama.calls[-1][0]


@pytest.mark.asyncio
async def test_retriever_refreshes_only_changed_entries_and_excludes_disabled_or_deleted(tmp_path):
    db = Database(tmp_path / "data")
    library = PoliteLibrary(db)
    ollama = FakeEmbeddingClient()
    retriever = PoliteRetriever(db, library, ollama)
    await retriever.retrieve("谢谢", [], limit=5)

    created = library.create_entry({
        "scene": "thank", "text": "这是新的感谢回复", "reminder": "只用于缓存失效测试", "enabled": True,
    })
    await retriever.retrieve("谢谢", [], limit=5)
    assert len(ollama.calls[-1]) == 2
    assert any("这是新的感谢回复" in text for text in ollama.calls[-1])

    library.update_entry(created["id"], {"text": "这是修改后的感谢回复"})
    await retriever.retrieve("谢谢", [], limit=5)
    assert len(ollama.calls[-1]) == 2
    assert any("这是修改后的感谢回复" in text for text in ollama.calls[-1])

    library.update_entry(created["id"], {"enabled": False})
    result = await retriever.retrieve("谢谢", [], limit=20)
    assert created["id"] not in {item["id"] for item in result}
    assert not db.one("SELECT entry_id FROM polite_embeddings WHERE entry_id=?", (created["id"],))

    other = library.create_entry({
        "scene": "care", "text": "准备删除的回复", "reminder": "测试删除", "enabled": True,
    })
    await retriever.retrieve("有点累", [], limit=5)
    assert db.one("SELECT entry_id FROM polite_embeddings WHERE entry_id=?", (other["id"],))
    library.delete_entry(other["id"])
    await retriever.retrieve("有点累", [], limit=5)
    assert not db.one("SELECT entry_id FROM polite_embeddings WHERE entry_id=?", (other["id"],))


@pytest.mark.asyncio
async def test_retriever_rejects_embedding_dimension_mismatch(tmp_path):
    db = Database(tmp_path / "data")
    library = PoliteLibrary(db)

    class WrongDimensions(FakeEmbeddingClient):
        async def embed(self, texts):
            return [[1.0, 0.0] if index == 0 else [1.0, 0.0, 0.0]
                    for index, _text in enumerate(texts)]

    retriever = PoliteRetriever(db, library, WrongDimensions())
    with pytest.raises(RouterLocalError) as error:
        await retriever.retrieve("谢谢", [], limit=5)
    assert error.value.reason == "invalid_embedding"


@pytest.mark.asyncio
async def test_retriever_rejects_risk_scenes_before_embedding(tmp_path):
    db = Database(tmp_path / "data")
    library = PoliteLibrary(db)
    ollama = FakeEmbeddingClient()
    retriever = PoliteRetriever(db, library, ollama)

    with pytest.raises(RouterLocalError) as error:
        await retriever.retrieve("我胸口疼应该吃什么药", [], limit=5)
    assert error.value.reason == "risk_detected"
    assert ollama.calls == []


@pytest.mark.asyncio
async def test_retriever_rebuilds_cache_when_same_model_changes_dimensions(tmp_path):
    db = Database(tmp_path / "data")
    library = PoliteLibrary(db)
    ollama = FakeEmbeddingClient()
    retriever = PoliteRetriever(db, library, ollama)
    await retriever.retrieve("谢谢", [], limit=5)

    original = ollama.embed

    async def three_dimensions(texts):
        base = await original(texts)
        return [vector + [0.0] for vector in base]

    ollama.embed = three_dimensions
    result = await retriever.retrieve("谢谢", [], limit=5)
    assert len(result) == 5
    assert {row["dimensions"] for row in db.rows("SELECT dimensions FROM polite_embeddings")} == {3}


def install_router_transport(app, *, choice="1", failure=None, captured=None):
    def handler(request):
        if failure:
            raise failure(request=request)
        payload = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0] for _ in payload["input"]]})
        if captured is not None:
            captured.append(payload)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": choice}, "done": True})

    transport = httpx.MockTransport(handler)
    app.state.reply_router.ollama.transport = transport
    return transport


@pytest.mark.asyncio
async def test_advisor_endpoint_fast_path_returns_one_compatible_option_without_agent(app, imported, monkeypatch):
    cid, _path = imported
    captured = []
    install_router_transport(app, choice="1", captured=captured)

    async def forbidden_fallback(*_args, **_kwargs):
        raise AssertionError("快速路径不得调用原有 Advisor")

    monkeypatch.setattr(app.state.advisor, "advise", forbidden_fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={
            "draft": "谢谢你提醒我带伞", "consent": True,
        })

    assert response.status_code == 200, response.text
    result = response.json()["data"]
    assert result["advice_basis"] == "router_fast_path"
    assert result["status"] == "ready"
    assert len(result["options"]) == 1
    assert result["options"][0]["evidence"] == []
    assert result["options"][0]["ready_to_send"] is True
    assert captured


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", [
    "请证明黎曼猜想", "唐朝安史之乱发生在哪一年？", "帮我设计一个包含数据库迁移的复杂系统",
])
async def test_selector_rejection_falls_back_to_existing_advisor(app, imported, monkeypatch, draft):
    cid, _path = imported
    install_router_transport(app, choice="0")
    calls = []

    async def fallback(contact_id, payload):
        calls.append((contact_id, payload))
        return {"status": "agent", "options": [], "marker": draft}

    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"draft": draft, "consent": True})

    assert response.json()["data"]["status"] == "agent"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_disabled_router_bypasses_ollama_and_preserves_advisor_result(app, imported, monkeypatch):
    cid, _path = imported
    app.state.config.update({"router": {"enabled": False}})

    def forbidden(_request):
        raise AssertionError("禁用 Router 后不得访问 Ollama")

    app.state.reply_router.ollama.transport = httpx.MockTransport(forbidden)
    expected = {"status": "unchanged", "options": [{"legacy": True}]}

    async def fallback(_contact_id, _payload):
        return expected

    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"draft": "你好", "consent": True})
    assert response.json()["data"] == expected


@pytest.mark.asyncio
async def test_missing_cloud_consent_reaches_existing_advisor_without_contacting_ollama(app, imported):
    cid, _path = imported
    calls = []

    def forbidden(request):
        calls.append(request)
        raise httpx.ConnectError("unexpected", request=request)

    app.state.reply_router.ollama.transport = httpx.MockTransport(forbidden)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"consent": False})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "CONSENT_REQUIRED"
    assert calls == []


@pytest.mark.asyncio
async def test_diagnostic_router_requires_consent_without_contacting_ollama(app, imported):
    cid, _path = imported
    calls = []

    def forbidden(request):
        calls.append(request)
        raise AssertionError("未确认时不得访问 Ollama")

    app.state.reply_router.ollama.transport = httpx.MockTransport(forbidden)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/router/decide", json={"draft": "你好"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "CONSENT_REQUIRED"
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"draft": "谢谢", "clarification_answers": ["补充信息"]},
    {"draft": "谢谢", "regenerate_strategy": "warm"},
])
async def test_followup_or_regeneration_bypasses_router(app, imported, monkeypatch, payload):
    cid, _path = imported
    calls = []

    def forbidden(request):
        calls.append(request)
        raise AssertionError("续答和重新生成不得访问 Ollama 路由")

    app.state.reply_router.ollama.transport = httpx.MockTransport(forbidden)

    async def fallback(_contact_id, received):
        return {"status": "agent", "received": received}

    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={**payload, "consent": True})
    assert response.json()["data"]["status"] == "agent"
    assert calls == []


@pytest.mark.asyncio
async def test_summary_only_privacy_bypasses_local_router(app, imported, monkeypatch):
    cid, _path = imported
    app.state.config.update({"privacy": {"summary_only": True}})
    calls = []

    def forbidden(request):
        calls.append(request)
        raise AssertionError("摘要模式不得向本地路由发送原文")

    app.state.reply_router.ollama.transport = httpx.MockTransport(forbidden)

    async def fallback(_contact_id, _payload):
        return {"status": "agent"}

    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"draft": "谢谢", "consent": True})
    assert response.json()["data"]["status"] == "agent"
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    ("connect", httpx.ConnectError), ("timeout", httpx.ReadTimeout), ("invalid", None),
    ("retrieval", None), ("empty", None),
])
async def test_local_router_failures_fall_back_once(app, imported, monkeypatch, failure):
    cid, _path = imported
    name, exception = failure
    if exception:
        install_router_transport(app, failure=exception)
    elif name == "invalid":
        install_router_transport(app, choice="not-a-number")
    else:
        install_router_transport(app, choice="1")
    if name == "retrieval":
        async def broken_retrieval(*_args, **_kwargs):
            raise RouterLocalError("retrieval_failed")
        monkeypatch.setattr(app.state.reply_router.retriever, "retrieve", broken_retrieval)
    if name == "empty":
        app.state.db.execute("UPDATE polite_library SET enabled=0")
    calls = []

    async def fallback(_contact_id, _payload):
        calls.append(True)
        return {"status": "agent", "options": []}

    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"draft": "你好呀", "consent": True})
    assert response.json()["data"]["status"] == "agent"
    assert calls == [True]


@pytest.mark.asyncio
async def test_router_sends_only_bounded_recent_dialogue_and_request_text(app, imported, monkeypatch):
    cid, _path = imported
    app.state.config.update({"router": {"recent_messages": 2}})
    rows = app.state.db.rows(
        "SELECT m.id FROM messages m JOIN sessions s ON s.id=m.session_id "
        "WHERE s.contact_id=? ORDER BY m.ts DESC,m.id DESC LIMIT 3", (cid,))
    app.state.db.execute("UPDATE messages SET text='你好呀' WHERE id=?", (rows[0]["id"],))
    app.state.db.execute("UPDATE messages SET text='早上好' WHERE id=?", (rows[1]["id"],))
    app.state.db.execute("UPDATE messages SET text='ROUTER_TOO_OLD' WHERE id=?", (rows[2]["id"],))
    captured = []
    install_router_transport(app, choice="1", captured=captured)

    async def forbidden_fallback(*_args, **_kwargs):
        raise AssertionError("不应回退")
    monkeypatch.setattr(app.state.advisor, "advise", forbidden_fallback)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={
            "draft": "谢谢你", "recent_text": "对方：你好", "consent": True,
        })
    assert response.status_code == 200, response.text
    prompt = captured[0]["messages"][1]["content"]
    assert "你好呀" in prompt and "早上好" in prompt
    assert "谢谢你" in prompt and "对方：你好" in prompt
    assert "ROUTER_TOO_OLD" not in prompt
    assert "persona" not in prompt and "SKILL.md" not in prompt and "radar" not in prompt
    assert '\"role\":\"me\",\"text\":\"谢谢你\"' in prompt


@pytest.mark.asyncio
async def test_fast_path_metric_records_selected_candidates_and_zero_cloud_usage(app, imported, monkeypatch):
    cid, _path = imported
    install_router_transport(app, choice="1")

    async def forbidden_fallback(*_args, **_kwargs):
        raise AssertionError("快速路径不得调用云端")
    monkeypatch.setattr(app.state.advisor, "advise", forbidden_fallback)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"draft": "谢谢你", "consent": True})
        metrics = await client.get("/api/router/metrics?limit=1")
    assert response.status_code == 200
    metric = metrics.json()["data"][0]
    assert metric["route"] == "fast"
    assert metric["reason"] == "selected"
    assert metric["candidate_ids"]
    assert metric["cloud_calls"] == 0
    assert metric["cloud_prompt_tokens"] == 0
    assert metric["cloud_completion_tokens"] == 0
    assert metric["api_cost"] == 0


@pytest.mark.asyncio
async def test_fallback_metric_uses_provider_usage_and_configured_prices(app, imported):
    cid, _path = imported
    install_router_transport(app, choice="0")
    app.state.config.update({"router": {
        "input_cost_per_million": 2.0, "output_cost_per_million": 4.0,
    }})

    async def metered_fallback(_contact_id, _payload):
        await app.state.llm.call("chat_roleplay", {"messages": []}, set())
        await app.state.llm.call("chat_roleplay", {"messages": []}, set())
        return {"status": "agent", "options": []}

    app.state.advisor.advise = metered_fallback
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={
            "draft": "谢谢你", "consent": True,
        })
        metric = (await client.get("/api/router/metrics?limit=1")).json()["data"][0]
    assert response.status_code == 200, response.text
    assert metric["route"] == "fallback"
    assert metric["reason"] == "rejected"
    assert metric["cloud_calls"] >= 1
    assert metric["cloud_prompt_tokens"] == metric["cloud_calls"] * 100
    assert metric["cloud_completion_tokens"] == metric["cloud_calls"] * 50
    expected = (metric["cloud_prompt_tokens"] * 2.0 + metric["cloud_completion_tokens"] * 4.0) / 1_000_000
    assert metric["api_cost"] == pytest.approx(expected)


@pytest.mark.asyncio
async def test_missing_provider_usage_or_prices_never_becomes_estimated_cost(app, imported, model):
    cid, _path = imported
    install_router_transport(app, choice="0")

    def no_usage(request):
        original = model(request)
        body = original.json()
        body.pop("usage", None)
        return httpx.Response(original.status_code, json=body)

    app.state.llm.transport = httpx.MockTransport(no_usage)
    async def metered_fallback(_contact_id, _payload):
        await app.state.llm.call("chat_roleplay", {"messages": []}, set())
        return {"status": "agent", "options": []}

    app.state.advisor.advise = metered_fallback
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={
            "draft": "请分析一个复杂问题", "consent": True,
        })
        metric = (await client.get("/api/router/metrics?limit=1")).json()["data"][0]
    assert response.status_code == 200, response.text
    assert metric["cloud_calls"] >= 1
    assert metric["cloud_prompt_tokens"] is None
    assert metric["cloud_completion_tokens"] is None
    assert metric["api_cost"] is None


@pytest.mark.asyncio
async def test_usage_collectors_are_isolated_between_concurrent_tasks():
    async def run(prompt, completion):
        with collect_usage() as usage:
            record_cloud_call()
            await asyncio.sleep(0)
            record_provider_usage({"prompt_tokens": prompt, "completion_tokens": completion})
            return usage.snapshot()

    left, right = await asyncio.gather(run(11, 7), run(101, 53))
    assert left == {"calls": 1, "prompt_tokens": 11, "completion_tokens": 7, "actual": True}
    assert right == {"calls": 1, "prompt_tokens": 101, "completion_tokens": 53, "actual": True}


@pytest.mark.asyncio
async def test_metric_api_exposes_only_privacy_safe_fields(app, imported, monkeypatch):
    cid, _path = imported
    install_router_transport(app, choice="1")
    async def fallback(*_args):
        return {"status": "agent"}
    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        await client.post(f"/api/contacts/{cid}/advisor", json={"draft": "PRIVATE_ROUTER_TEXT", "consent": True})
        response = await client.get("/api/router/metrics?limit=10")
    serialized = json.dumps(response.json(), ensure_ascii=False)
    assert "PRIVATE_ROUTER_TEXT" not in serialized
    assert set(response.json()["data"][0]) == {
        "id", "contact_id", "route", "reason", "candidate_ids", "selector_ms", "cloud_calls",
        "cloud_prompt_tokens", "cloud_completion_tokens", "api_cost", "latency_ms", "created_at",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"draft": "请证明黎曼猜想"},
    {"draft": "唐朝安史之乱发生在哪一年？"},
    {"draft": "帮我设计一个包含数据库迁移的复杂系统"},
    {"draft": "谢谢，顺便帮我设计一个系统"},
    {"draft": "你好，1加1等于多少"},
    {"draft": "谢谢你，能解释一下相对论吗"},
    {"draft": "谢谢你帮我复习历史，不过安史之乱是哪一年"},
    {"draft": "谢谢你帮我复习历史以及设计数据库迁移方案"},
    {"draft": "谢谢你帮我复习历史顺便写篇论文"},
    {"draft": "谢谢你帮我复习历史再帮我做道题"},
    {"draft": "这个事情怎么办"},
    {"draft": "一个无法确定用途的输入"},
    {"draft": "   "},
    {"draft": "谢谢", "recent_text": "对方：请解释量子纠缠"},
    {"draft": "谢谢", "recent_text": "对方：这本书值得看吗"},
    {"draft": "请设计系统" + "你好" * 2200},
    {"draft": "谢谢", "recent_text": "请设计系统" + "你好" * 2200},
])
async def test_admission_rejects_noncasual_before_any_local_request(app, imported, monkeypatch, payload):
    cid, _ = imported
    calls, local_calls = [], []

    def would_select_one(request):
        local_calls.append(request.url.path)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1., 0.] for _ in json.loads(request.content)["input"]]})
        return httpx.Response(200, json={"message": {"content": "1"}})

    app.state.reply_router.ollama.transport = httpx.MockTransport(would_select_one)

    async def fallback(contact_id, received):
        calls.append((contact_id, received))
        return {"status": "original_advisor", "options": []}

    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"consent": True, **payload})
        metric = (await client.get("/api/router/metrics?limit=1")).json()["data"][0]
    assert response.status_code == 200, response.text
    assert response.json()["data"]["status"] == "original_advisor"
    assert len(calls) == 1
    assert local_calls == []
    assert metric["route"] == "fallback"
    assert metric["reason"] == "not_casual"
    assert metric["candidate_ids"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", ["你好呀", "谢谢你提醒我带伞", "谢谢你帮我复习历史", "晚安，回头聊"])
async def test_admission_allows_explicit_casual_into_selector(app, imported, monkeypatch, draft):
    cid, _ = imported
    captured = []
    install_router_transport(app, choice="1", captured=captured)

    async def forbidden(*_args):
        raise AssertionError("可识别的低风险日常互动应继续选择候选")

    monkeypatch.setattr(app.state.advisor, "advise", forbidden)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"draft": draft, "consent": True})
    assert response.status_code == 200, response.text
    assert response.json()["data"]["advice_basis"] == "router_fast_path"
    assert len(captured) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("latest", ["请证明黎曼猜想", "这本书值得看吗", "药" + "你好" * 2200], ids=["task", "unknown_question", "long_risk"])
async def test_admission_checks_complete_latest_partner_message(app, imported, monkeypatch, latest):
    cid, _ = imported
    row = app.state.db.one("SELECT m.id FROM messages m JOIN sessions s ON s.id=m.session_id "
                           "WHERE s.contact_id=? AND m.sender='them' ORDER BY m.ts DESC,m.id DESC LIMIT 1", (cid,))
    app.state.db.execute("UPDATE messages SET text=? WHERE id=?", (latest, row["id"]))
    local_calls, calls = [], []

    def unexpected(request):
        local_calls.append(request.url.path)
        raise AssertionError("任务或风险上下文不得进入 Ollama")

    app.state.reply_router.ollama.transport = httpx.MockTransport(unexpected)

    async def fallback(*_args):
        calls.append(True)
        return {"status": "agent"}

    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(f"/api/contacts/{cid}/advisor", json={"draft": "谢谢", "consent": True})
        metric = (await client.get("/api/router/metrics?limit=1")).json()["data"][0]
    assert response.status_code == 200, response.text
    assert calls == [True]
    assert local_calls == []
    assert metric["reason"] == ("risk_detected" if latest.startswith("药") else "not_casual")


@pytest.mark.asyncio
@pytest.mark.parametrize(("enabled", "label", "incoming", "reason"), [
    (False, 3, "我今天终于赢了一局", "not_casual"),
    (True, 3, "我今天终于赢了一局", "selected"),
    (True, 5, "我今天终于赢了一局", "q1_deferred"),
    (True, 6, "我今天终于赢了一局", "q1_deferred"),
    (True, 7, "我今天终于赢了一局", "q1_deferred"),
    (True, None, "我今天终于赢了一局", "q1_unavailable"),
    (True, 3, "我想托你去趟银行", "not_casual"),
])
async def test_q1_setting_controls_advisor_routing(app, imported, monkeypatch, enabled, label, incoming, reason):
    cid, _ = imported
    messages = []
    selected = []
    install_router_transport(app, captured=selected)

    async def classify(history, text, draft, timeout):
        messages.append((text, draft))
        return label

    async def fallback(*_args):
        return {"status": "original_advisor"}

    monkeypatch.setattr(app.state.reply_router.q1, "classify", classify)
    monkeypatch.setattr(app.state.advisor, "advise", fallback)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        default = (await client.get("/api/settings")).json()["data"]["router"]
        assert default["q1_enabled"] is False
        saved = await client.put("/api/settings", json={"router": {"q1_enabled": enabled}})
        assert saved.json()["data"]["router"]["q1_enabled"] is enabled
        response = await client.post(f"/api/contacts/{cid}/advisor", json={
            "recent_text": f"对方：{incoming}", "draft": "真不错", "consent": True,
        })
        metric = (await client.get("/api/router/metrics?limit=1")).json()["data"][0]

    assert response.status_code == 200
    assert metric["reason"] == reason
    assert messages == ([(incoming, "真不错")] if reason != "not_casual" else [])
    assert bool(selected) == (reason == "selected")
    result = response.json()["data"]
    if reason == "selected":
        assert result["advice_basis"] == "router_fast_path"
    else:
        assert result["status"] == "original_advisor"
