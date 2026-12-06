import json

import pytest

from echotrace.ingest.canonical import message_fingerprint, model_message
from echotrace.ingest.cleaner import import_files
from echotrace.distill.pipeline import Pipeline, validate_full_coverage
from echotrace.llm.budget import plan_request_budget
from echotrace.llm.client import build_request
from echotrace.util import AppError, dumps, read_json, write_json


def row(text):
    return {"sequence": 0, "evidence_id": "m000001", "msg_id": "fiction-1",
            "ts": 1760000000, "sender": "them", "text": text, "kind": "text"}


def test_qce_structured_message_sends_only_authored_text_and_keeps_raw_fingerprint():
    original = row(dumps({"text": "虚构本人正文", "html": "", "elements": [
        {"type": "reply", "data": {"content": "虚构嵌入引文"}}],
        "resources": [{"url": "fiction://resource"}], "mentions": []}))
    before = message_fingerprint([original])

    view = model_message(original)

    assert view["text"] == "虚构本人正文"
    assert "虚构嵌入引文" not in dumps(view)
    assert "fiction://resource" not in dumps(view)
    assert original["text"].startswith("{")
    assert message_fingerprint([original]) == before


def test_non_qce_json_text_remains_literal():
    original = row('{"text":"这是聊天正文里的 JSON"}')

    assert model_message(original)["text"] == original["text"]


def test_old_full_checkpoint_cannot_reuse_new_model_view(app, imported, tmp_path):
    contact_id, _ = imported
    target = tmp_path / "old-full"
    (target / "inputs").mkdir(parents=True)
    revision = app.state.db.one("SELECT revision FROM contacts WHERE id=?", (contact_id,))["revision"]
    write_json(target / "manifest.json", {"source_revision": revision,
                                           "planner_version": "full-open-map-v4"})
    pipeline = Pipeline(app.state.db, app.state.config, app.state.jobs, app.state.llm)

    with pytest.raises(AppError) as error:
        pipeline.prepare_full(contact_id, target, {}, {}, {}, "虚构人物")

    assert error.value.code == "PLANNER_VERSION_CHANGED"


def test_full_map_initial_request_reserves_available_eight_thousand_output(app):
    settings = app.state.llm.settings()
    settings.update(max_tokens=8192, context_window=131072)
    context = {"messages": [{"id": "m000001", "text": "虚构消息", "sender": "them"}],
               "first_coverage_ids": ["m000001"], "target_name": "虚构人物"}
    request = build_request(app.state.llm, "full_map", settings, context)

    budget = plan_request_budget("full_map", settings, request, content_value=context)

    assert budget.output_reserve == 8192


def test_full_preflight_rejects_budget_below_map_and_quote_floor_before_writing(app, imported, tmp_path):
    contact_id, _ = imported
    target = tmp_path / "underfunded-full"
    pipeline = Pipeline(app.state.db, app.state.config, app.state.jobs, app.state.llm)

    with pytest.raises(AppError) as error:
        pipeline.prepare_full(contact_id, target, {"token_limit": 1}, {"total": 600},
                              app.state.llm.settings(), "虚构人物")

    assert error.value.code == "TOKEN_BUDGET_EXCEEDED"
    assert not (target / "manifest.json").exists()
    assert not list((target / "inputs").glob("*.json"))


def test_qce_import_keeps_raw_but_full_plan_uses_authored_view(app, tmp_path):
    source = tmp_path / "fictional-qce.json"
    rows = []
    for index, sender in enumerate(("fiction-me", "fiction-peer")):
        rows.append({"id": f"fiction-{index}", "timestamp": 1760000000 + index,
                     "sender": {"uid": sender, "name": sender}, "type": "reply",
                     "content": {"text": f"虚构正文 {index}", "html": "", "elements": [
                         {"type": "reply", "data": {"content": "虚构嵌入引文"}}],
                         "resources": [], "mentions": []}})
    source.write_text(json.dumps({"messages": rows}, ensure_ascii=False), encoding="utf-8")
    imported = import_files(app.state.db, app.state.config, [source], "虚构人物",
                            "fiction-peer", ["fiction-me"])
    target = tmp_path / "version"
    pipeline = Pipeline(app.state.db, app.state.config, app.state.jobs, app.state.llm)

    manifest = pipeline.prepare_full(imported["contact_id"], target,
                                     {"token_limit": 500000}, {"total": 2},
                                     app.state.llm.settings(), "虚构人物")
    planned = read_json(target / "inputs" / manifest["chunks"][0])
    stored = app.state.db.one("SELECT text FROM messages WHERE evidence_id='m000001' "
                              "AND session_id IN (SELECT id FROM sessions WHERE contact_id=?)",
                              (imported["contact_id"],))

    assert manifest["plan_mode"] == "Whole"
    assert [message["text"] for message in planned] == ["虚构正文 0", "虚构正文 1"]
    assert "虚构嵌入引文" in stored["text"]
    assert len(validate_full_coverage(app.state.db, imported["contact_id"], target, manifest)) == 2
