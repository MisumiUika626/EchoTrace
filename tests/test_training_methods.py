from collections import Counter

import numpy as np

from experiments.small_models.public_experiment import fit_linear
from experiments.small_models.single_sentence import read_cases
from scripts.benchmark_training_methods import OUT, contrast_pairs, grouped_folds
from scripts.single_sentence_models import PILOT, read


def test_default_regularization_keeps_existing_fit():
    x = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]])
    default, _ = fit_linear(x, [[0], [0], [1], [1]], seed=11, weighted=True)
    explicit, _ = fit_linear(x, [[0], [0], [1], [1]], seed=11, weighted=True, C=1)
    weaker, _ = fit_linear(x, [[0], [0], [1], [1]], seed=11, weighted=True, C=10)
    np.testing.assert_array_equal(default.coef_, explicit.coef_)
    assert np.linalg.norm(weaker.coef_) > np.linalg.norm(default.coef_)


def test_groups_original_dialogue_and_pairs():
    rows = read_cases(OUT / "train.tsv")
    originals = {r["id"]: r for r in read(PILOT / "train.json")}
    folds = grouped_folds(rows, originals)
    groups = {}
    for row, fold in zip(rows, folds):
        assert groups.setdefault(row["group"], fold["fold"]) == fold["fold"]
        if row["source"] in originals:
            source = originals[row["source"]]
            key = (source["source"], source["original_dialogue_id"])
            assert groups.setdefault(key, fold["fold"]) == fold["fold"]
    pairs = contrast_pairs(rows)
    assert len({tuple(sorted((p["left"], p["right"]))) for p in pairs}) == 256
    assert Counter(p["left_label"] for p in pairs if p["target"] == 1) == dict.fromkeys(range(8), 16)
    assert all((p["left_label"] == p["right_label"]) == bool(p["target"]) for p in pairs)
    assert all(p["left"] != p["right"] for p in pairs)


def test_acceptance_checks_frozen_sources(tmp_path, monkeypatch):
    import json

    import pytest

    from scripts import accept_training_methods as acceptance
    from scripts.single_sentence_models import digest

    source = tmp_path / "source.py"
    source.write_text("version one")
    (tmp_path / "protocol.json").write_text(json.dumps({"files": {str(source): digest(source)}}))
    monkeypatch.setattr(acceptance, "OUT", tmp_path)
    acceptance.verify_protocol()
    source.write_text("version two")
    with pytest.raises(ValueError, match="frozen"):
        acceptance.verify_protocol()


def test_acceptance_freezes_direct_model_and_scoring():
    from scripts import accept_training_methods as acceptance
    from scripts.single_sentence_models import ROOT

    files = acceptance.extra_frozen_files(["Tuned", "C3", "C1", "Q1", "C2"])
    assert OUT / "C3-model.json" in files
    assert OUT / "Tuned-model.json" in files
    assert ROOT / "experiments/small_models/single_sentence.py" in files
    assert ROOT / "scripts/benchmark_single_sentence.py" in files
