import httpx
import pytest

from echotrace.app import create_app


@pytest.mark.asyncio
async def test_polite_suggestions_work_without_contact_profile_or_model(tmp_path, monkeypatch):
    app = create_app(tmp_path / "data")
    touched_sql = []
    original_rows = app.state.db.rows

    def guarded_rows(sql, args=()):
        touched_sql.append(sql.lower())
        assert "contacts" not in sql.lower()
        assert "messages" not in sql.lower()
        assert "personas" not in sql.lower()
        assert "quotes" not in sql.lower()
        return original_rows(sql, args)

    async def forbidden_model_call(*args, **kwargs):
        raise AssertionError("通用礼貌建议不得调用模型")

    monkeypatch.setattr(app.state.llm, "call", forbidden_model_call)

    monkeypatch.setattr(app.state.db, "rows", guarded_rows)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post("/api/polite-suggestions", json={"text": "谢谢你提醒我", "limit": 2})

    assert response.status_code == 200
    result = response.json()["data"]
    assert result["label"] == "通用礼貌建议，未使用联系人画像或聊天证据"
    assert result["scene"] == "thank"
    assert len(result["candidates"]) == 2
    assert touched_sql and all("polite_library" in sql for sql in touched_sql)


@pytest.mark.asyncio
async def test_polite_library_api_supports_user_crud_and_builtin_toggle(tmp_path):
    app = create_app(tmp_path / "data")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        entries = (await client.get("/api/polite-library?scene=thank&enabled=true")).json()["data"]
        builtin = next(entry for entry in entries if entry["source"] == "builtin")

        disabled = await client.patch(f"/api/polite-library/{builtin['id']}", json={"enabled": False})
        assert disabled.status_code == 200
        assert disabled.json()["data"]["enabled"] is False
        rejected = await client.delete(f"/api/polite-library/{builtin['id']}")
        assert rejected.status_code == 400
        assert rejected.json()["error"]["code"] == "BUILTIN_READ_ONLY"

        created = await client.post("/api/polite-library", json={
            "scene": "respond_share",
            "text": "<script>只是普通文本</script>",
            "reminder": "由前端按文本展示",
            "enabled": True,
        })
        assert created.status_code == 200
        user = created.json()["data"]
        assert user["text"] == "<script>只是普通文本</script>"

        updated = await client.patch(f"/api/polite-library/{user['id']}", json={
            "scene": "close", "text": "那我们回头聊。", "reminder": "自然收尾", "enabled": True
        })
        assert updated.json()["data"]["scene"] == "close"
        assert (await client.delete(f"/api/polite-library/{user['id']}")).status_code == 200
        current = (await client.get("/api/polite-library")).json()["data"]
        assert all(entry["id"] != user["id"] for entry in current)


@pytest.mark.asyncio
async def test_polite_suggestions_risk_boundary_is_exposed_by_api(tmp_path):
    app = create_app(tmp_path / "data")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post("/api/polite-suggestions", json={
            "text": "我觉得应该马上停药，你同意吧？", "scene": "agree_view"
        })

    assert response.status_code == 200
    result = response.json()["data"]
    assert result["scene"] == "safety"
    assert result["risk"] == "medical"
    assert all(candidate["scene"] == "safety" for candidate in result["candidates"])
