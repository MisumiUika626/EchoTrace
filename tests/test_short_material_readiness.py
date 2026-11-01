"""Insufficient fictional chats have a clear local state without publication."""
import json

import httpx

from echotrace.ingest.cleaner import import_files


async def test_short_material_reports_readiness_without_creating_a_candidate(app, tmp_path):
    path = tmp_path / "short-fiction.jsonl"
    rows = [
        {"msgId": "fiction-1", "sender": {"uid": "fiction-me", "name": "我"},
         "msgTime": 1767279600, "kind": "text", "text": "明天去图书馆吗"},
        {"msgId": "fiction-2", "sender": {"uid": "fiction-them", "name": "虚构人物"},
         "msgTime": 1767279660, "kind": "text", "text": "还没确定"},
    ]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    cid = import_files(app.state.db, app.state.config, [path], "虚构人物", "fiction-them", ["fiction-me"])["contact_id"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        detail = (await client.get(f"/api/contacts/{cid}")).json()["data"]
        assert detail["distill_readiness"] == {
            "state": "insufficient_messages", "available": 2, "required": 200,
            "can_start_full": False,
        }
        rejected = (await client.post(f"/api/contacts/{cid}/distill", json={"consent": True})).json()
        assert rejected["error"]["code"] == "NOT_ENOUGH_DATA"
    assert not app.state.db.rows("SELECT id FROM jobs WHERE kind='distill'")
    assert not app.state.db.rows("SELECT version FROM personas WHERE contact_id=?", (cid,))
