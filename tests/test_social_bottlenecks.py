from pathlib import Path

from experiments.small_models.short_corpus import eligible_entries
from scripts import diagnose_social_bottlenecks as audit
from scripts.benchmark_reply_router import read_json


def test_raw_parse_errors_never_default_to_a_social_label():
    assert audit.parse_code({"message": {"content": "1"}, "done_reason": "stop"}, {0, 1, 2}) == {
        "code": 1,
        "error": None,
    }
    for text in ("随口感叹", "4", "", '{"label":1}', "1 because thanks"):
        result = audit.parse_code({"message": {"content": text}}, {0, 1, 2})
        assert result["code"] is None and result["error"]
    assert audit.parse_code({"message": {"content": "1"}, "done_reason": "length"}, {0, 1})["error"] == "truncated"


def test_lament_reuses_frustration_but_not_fatigue_or_praise():
    entries = read_json(Path(__file__).parent / "fixtures/short_corpus/v1/corpus.json")
    decision = {"intent": "casual", "partner_act": "lament", "function": "empathy", "response_need": "acknowledge"}
    ids = {r["id"] for r in eligible_entries(entries, decision)}
    assert "short-empathy-06" in ids
    assert "short-empathy-01" not in ids
    assert "short-praise-01" not in ids
    assert not eligible_entries(entries, {**decision, "response_need": "concrete"})


def test_permission_cannot_be_expanded_by_a_model_or_fallback():
    from experiments.small_models.social_permission import check_permission

    settings = {"social": True, "light_opinion": True, "task_acceptance": False, "personal_decision": False}
    assert check_permission(settings, "social", origin="reviewed_corpus")["allowed"]
    assert not check_permission(settings, "task_acceptance", origin="reviewed_corpus")["allowed"]
    assert not check_permission(settings, "personal_decision", origin="reviewed_corpus")["allowed"]
    # Even a purported social generated draft requires review: its content is untrusted.
    assert not check_permission(settings, "social", origin="free_generation")["allowed"]
    assert not check_permission(settings, "unknown", origin="reviewed_corpus")["allowed"]
    assert not check_permission({"social": "true"}, "social", origin="reviewed_corpus")["allowed"]


def test_expanded_pool_keeps_known_fatigue_thanks_and_achievement_constraints():
    from scripts.compare_social_pools import pool_for_classes
    entries = read_json(Path(__file__).parent / 'fixtures/short_corpus/v1/corpus.json')
    rows = pool_for_classes(entries, [1, 2, 3, 4], '这代码又报错了')
    ids = {r['id'] for r in rows}
    assert 'short-empathy-06' in ids
    assert 'short-empathy-01' not in ids
    assert not any(r['function'] in {'close', 'respond_thanks', 'celebrate'} for r in rows)
