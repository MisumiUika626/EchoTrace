from collections import Counter
from pathlib import Path

import pytest

from experiments.small_models.single_sentence import (
    decode,
    grade,
    rank_baselines,
    read_cases,
    validate_evaluation_sets,
)
from scripts import benchmark_single_sentence as bench

DATA = Path(__file__).resolve().parent / "fixtures/short_corpus/single_sentence_v1"


def test_strict_eight_way_decoding():
    assert decode(" 7 ", False) == (7, None)
    assert decode(" ", False) == (None, "empty")
    assert decode("8", False) == (None, "invalid_number")
    assert decode("5", True) == (None, "truncated")


def test_frozen_pairs_and_group_isolation():
    dev, acceptance = [read_cases(DATA / f"{split}.tsv") for split in ("dev", "acceptance")]
    validate_evaluation_sets(dev, acceptance)
    assert Counter(r["label"] for r in acceptance if r["pair"]) == {5: 9, 7: 3}
    with pytest.raises(ValueError):
        validate_evaluation_sets(dev, [{**r, "group": dev[0]["group"]} for r in acceptance])


def test_gates_and_invalid_outputs():
    cases = read_cases(DATA / "acceptance.tsv")
    rows = [{**r, "predicted": r["label"], "error": None, "ms": 2} for r in cases]
    assert grade(rows, "acceptance")["passed"]
    req = [r for r in rows if r["label"] == 5]
    req[0].update(predicted=0)
    req[1].update(predicted=4)
    result = grade(rows, "acceptance")
    assert not result["passed"] and result["request_chat"] == 2
    assert sum(result["pairs"].values()) == 5
    req[1].update(predicted=None, error="truncated")
    result = grade(rows, "acceptance")
    assert result["invalid"]["truncated"] == 1 and result["valid"] == 79
    assert sum(result["matrix"][5]) == 9
    base = {"passed": False, "correct": 33, "request_chat": 2, "p50_ms": 10}
    assert rank_baselines({"C1": base, "Q1": {**base, "request_chat": 1, "p50_ms": 100}}) == "Q1"


@pytest.mark.parametrize("passing", [False, True])
async def test_acceptance_gate_and_resume(tmp_path, monkeypatch, passing):
    dev, acceptance = (read_cases(DATA / name) for name in ("dev.tsv", "acceptance.tsv"))
    # Only the fake predictor uses this oracle; it lets us exercise both gates.
    labels = {r["text"]: r["label"] for r in dev + acceptance}
    seen = Counter()

    async def load(name, output, base_path):
        async def predict(text):
            seen[name, text] += 1
            prediction = labels.get(text, 0) if passing and name == "C1" else 0
            return {"raw": str(prediction)}
        return predict

    monkeypatch.setattr(bench, "load_predictor", load)
    await bench.run("dev", tmp_path, None)
    assert bench.read(tmp_path / "baseline-decision.json")["passed"] == passing
    if passing:
        await bench.run("acceptance", tmp_path, None)
        before = seen.copy()
        await bench.run("acceptance", tmp_path, None)
        assert before == seen
        assert bench.read(tmp_path / "verdict.json")["passed"]
    else:
        with pytest.raises(ValueError, match="reserved"):
            await bench.run("acceptance", tmp_path, None)
        assert not (tmp_path / "acceptance-lock.json").exists()
    for r in acceptance:
        for name in ("C1", "Q1"):
            assert seen[name, r["text"]] == int(passing)


def test_resume_rejects_wrong_model_and_inconsistent_decode(tmp_path):
    import json

    case = read_cases(DATA / 'dev.tsv')[0]
    path = tmp_path / 'dev-Q1.jsonl'
    for bad in (
        {**case, 'model': 'C1', 'raw': '0', 'predicted': 0, 'error': None, 'ms': 1},
        {**case, 'model': 'Q1', 'raw': '0', 'predicted': 5, 'error': None, 'ms': 1},
    ):
        path.write_text(json.dumps(bad) + '\n')
        with pytest.raises(ValueError, match='prediction'):
            bench.completed(path, [case])
