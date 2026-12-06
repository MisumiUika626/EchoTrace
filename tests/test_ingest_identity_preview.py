import json

import pytest

from echotrace.ingest.cleaner import preview
from echotrace.ingest.cleaner import import_files
from echotrace.util import AppError


def test_preview_counts_late_speaker_without_exposing_more_message_bodies(tmp_path):
    path = tmp_path / "fictional.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for index in range(501):
            sender = "fiction-me" if index % 2 else "fiction-them"
            handle.write(json.dumps({"id": index, "timestamp": 1760000000 + index,
                                     "sender": sender, "text": "虚构消息"}, ensure_ascii=False) + "\n")
        handle.write(json.dumps({"id": 501, "timestamp": 1760000501,
                                 "sender": "fiction-late-alias", "text": "虚构末条"}, ensure_ascii=False) + "\n")

    result = preview([path])

    assert len(result["messages"]) == 50
    assert {speaker["identity"]: speaker["count"] for speaker in result["speakers"]} == {
        "fiction-me": 250, "fiction-them": 251, "fiction-late-alias": 1,
    }


def test_preview_groups_nickname_changes_by_stable_identity(tmp_path):
    path = tmp_path / "fictional.jsonl"
    rows = [
        {"id": 1, "timestamp": 1760000001, "sender": {"uid": "fiction-uid", "name": "甲"}, "text": "虚构一"},
        {"id": 2, "timestamp": 1760000002, "sender": {"uid": "fiction-uid", "name": "乙"}, "text": "虚构二"},
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")

    result = preview([path])

    assert len(result["speakers"]) == 1
    assert result["speakers"][0]["identity"] == "fiction-uid"
    assert result["speakers"][0]["count"] == 2


def test_preview_applies_the_same_system_filter_as_import(tmp_path):
    path = tmp_path / "fictional.jsonl"
    rows = [
        {"id": 1, "timestamp": 1760000001, "sender": "fiction-me", "text": "虚构一"},
        {"id": 2, "timestamp": 1760000002, "sender": "fiction-system", "text": "系统提示", "system": True},
        {"id": 3, "timestamp": 1760000003, "sender": "fiction-them", "text": "虚构二"},
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")

    result = preview([path], filter_system=True)

    assert {speaker["identity"] for speaker in result["speakers"]} == {"fiction-me", "fiction-them"}
    assert len(result["messages"]) == 2


def test_import_rejects_different_peer_under_existing_contact_with_actionable_error(app, tmp_path):
    def source(name, peer):
        path = tmp_path / name
        rows = [
            {"id": f"{name}-1", "timestamp": 1760000001, "sender": "fiction-me", "text": "虚构一"},
            {"id": f"{name}-2", "timestamp": 1760000002, "sender": peer, "text": "虚构二"},
        ]
        path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
        return path

    db, config = app.state.db, app.state.config
    first = import_files(db, config, [source("first.jsonl", "fiction-peer-a")],
                         "虚构称呼", "shared-label", ["fiction-me"])
    with pytest.raises(AppError) as error:
        import_files(db, config, [source("second.jsonl", "fiction-peer-b")],
                     "虚构称呼", "shared-label", ["fiction-me"])

    assert error.value.code == "IDENTITY_CONFLICT"
    assert "联系人 UID" in error.value.message
    assert db.one("SELECT COUNT(*) AS n FROM messages m JOIN sessions s ON s.id=m.session_id "
                  "WHERE s.contact_id=?", (first["contact_id"],))["n"] == 2
