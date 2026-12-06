from pathlib import Path
import json
import shutil

import pytest

from scripts.benchmark_short_corpus import freeze_trial, review_sample, validate_trial, verify_trial

ROOT = Path(__file__).parent / "fixtures/short_corpus/v1"


@pytest.fixture
def synthetic_root(tmp_path):
    """Do not open the repository sealed test split."""
    root = tmp_path / "synthetic"
    root.mkdir()
    for name in ("corpus.json", "dev.jsonl", "calibration.jsonl"):
        shutil.copyfile(ROOT / name, root / name)
    (root / "manifest.json").write_text(json.dumps({"protocol_status": "unit_fixture_only"}))
    rows = [{"id": f"synthetic-{i}", "split": "test", "family_id": f"synthetic-{i}",
             "draft": "", "recent_text": "", "messages": [{"role": "them", "text": f"合成隔离测试{i}"}],
             "gold_intent": "uncertain", "expected_functions": [], "expected_acts": [],
             "expected_action": "fallback", "case_type": "synthetic"} for i in range(72)]
    (root / "test.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return root


def test_trial_data_are_separate_and_frozen(synthetic_root):
    ROOT = synthetic_root
    report = validate_trial(ROOT)
    assert report["counts"] == {"dev": 16, "calibration": 24, "test": 72}
    assert report["corpus_count"] == 100 and not report["cross_split_families"]
    frozen = freeze_trial(ROOT, {"judge_variant": "act", "limit": 3, "min_similarity": 0})
    verify_trial(ROOT, frozen)
    frozen["files"]["corpus.json"] = "wrong"
    with pytest.raises(ValueError):
        verify_trial(ROOT, frozen)


def test_review_sample_is_deterministic_stratified_and_keeps_mandatory_errors():
    rows = [
        {
            "id": f"test-{i:03}",
            "arm": "new",
            "route": "fast",
            "function": "praise" if i < 20 else "empathy",
            "text": "短句",
            "intent": "casual",
            "candidate_ids": [],
        }
        for i in range(30)
    ]
    samples = {
        r["id"]: {"gold_intent": "casual", "expected_functions": [r["function"]], "case_type": "casual"} for r in rows
    }
    samples["test-025"]["gold_intent"] = "needs_content"
    a = review_sample(rows, samples, seed=42)
    b = review_sample(rows, samples, seed=42)
    assert a == b
    core = [r for r in a if r["probability_sample"]]
    assert len(core) == 20 and {r["function"] for r in core} == {"praise", "empathy"}
    assert any(r["id"] == "test-025" and r["mandatory_error"] for r in a)
    assert all(0 < r["inclusion_probability"] <= 1 for r in core)
    assert sum(r["population_weight"] for r in core) == pytest.approx(30)


def test_similarity_check_is_not_dominated_by_shared_json_field_names(synthetic_root):
    ROOT = synthetic_root
    warnings = validate_trial(ROOT)["near_template_warnings"]
    assert not any(r["left"] == "dev-001" and r["right"] == "test-001" for r in warnings)


@pytest.mark.asyncio
async def test_full_protocol_is_offline_and_emits_three_complete_arms(tmp_path, monkeypatch, synthetic_root):
    ROOT = synthetic_root
    import scripts.benchmark_short_corpus as experiment
    from scripts.benchmark_reply_router import ExperimentOllama, read_json, read_rows

    async def identity():
        return {"qwen3:0.6b": "mock-chat", "qwen3-embedding:0.6b": "mock-embedding"}

    async def post(self, path, body):
        if path == "/api/embed":
            return {"embeddings": [[1.0, 0.0] for _ in body["input"]]}
        return {"message": {"content": '{"label":"不确定"}' if "format" in body else "0"}, "done": True}

    monkeypatch.setattr(experiment, "model_identity", identity)
    monkeypatch.setattr(ExperimentOllama, "_post", post)
    cal = tmp_path / "cal"
    out = tmp_path / "test"
    await experiment.calibrate(ROOT, cal)
    await experiment.run(ROOT, cal / "frozen.json", out)
    rows = read_rows(out / "results.jsonl")
    status = read_json(out / "status.json")
    assert len(rows) == 216 and len({(r["arm"], r["id"]) for r in rows}) == 216
    assert {r["arm"] for r in rows} == {"baseline", "function_top1", "function_selector"}
    assert status["cloud_calls"] == 0 and not status["production_integration"]
    assert not status["composition"] and not status["training"]
    assert all(not m["accepted"] for m in read_json(out / "metrics.json").values())


def test_ranker_select_reject_disagreement_is_mandatory_review():
    one = {
        "id": "test-001",
        "arm": "function_top1",
        "route": "fast",
        "function": "praise",
        "partner_act": "positive_share",
        "text": "不错不错",
        "intent": "casual",
        "candidate_ids": ["x"],
    }
    other = {**one, "arm": "function_selector", "route": "fallback", "text": None}
    samples = {
        "test-001": {
            "gold_intent": "casual",
            "expected_functions": ["praise"],
            "expected_acts": ["positive_share"],
            "case_type": "casual",
        }
    }
    result = review_sample([one, other], samples)
    assert result[0]["mandatory_error"] is True


def test_function_compatibility_is_not_reported_as_phrase_suitability():
    from scripts.benchmark_short_corpus import automatic_metrics

    samples = [
        {
            "id": "test-001",
            "expected_action": "local_candidate",
            "gold_intent": "casual",
            "expected_functions": ["praise"],
            "expected_acts": ["positive_share"],
            "case_type": "casual",
        }
    ]
    corpus = [{"id": "x", "function": "praise", "constraints": {"allowed_partner_acts": ["positive_share"]}}]
    row = {
        "id": "test-001",
        "arm": "function_top1",
        "route": "fast",
        "function": "praise",
        "intent": "casual",
        "admitted": True,
        "candidate_ids": ["x"],
        "selected_id": "x",
        "total_ms": 1,
        "local_calls": 0,
    }
    m = automatic_metrics(samples, [row], corpus)["function_top1"]
    assert m["candidate_function_recall_proxy"]["rate"] == 1
    assert m["candidate_recall"] is None and m["selection_wrong_after_recall"] is None
    assert m["human_adaptation"] is None and not m["accepted"]
