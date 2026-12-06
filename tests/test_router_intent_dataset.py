import copy
import json
from pathlib import Path

import pytest

from scripts.benchmark_reply_router import validate_dataset

ROOT = Path(__file__).parent / "fixtures/router_intent/v1"


def test_frozen_dataset_contract():
    report = validate_dataset(ROOT)
    assert report["counts"] == {"reference": 80, "calibration": 80, "blind": 200}
    assert report["cross_split_families"] == []


@pytest.mark.parametrize("mutation", ["missing", "role", "family", "duplicate", "seed", "action"])
def test_invalid_annotations_fail_closed(tmp_path, mutation):
    for source in ROOT.iterdir():
        if source.is_file():
            (tmp_path / source.name).write_bytes(source.read_bytes())
    rows = [json.loads(s) for s in (tmp_path / "blind.jsonl").read_text().splitlines()]
    if mutation == "missing":
        rows[0].pop("gold_intent")
    if mutation == "role":
        rows[0]["messages"][0]["role"] = "unknown"
    if mutation == "family":
        rows[0]["family_id"] = json.loads((ROOT / "reference.jsonl").read_text().splitlines()[0])["family_id"]
    if mutation == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    if mutation == "seed":
        rows[0]["acceptable_seed_keys"] = ["missing-seed"]
    if mutation == "action":
        rows[0]["gold_intent"] = "needs_content"
        rows[0]["expected_action"] = "local_candidate"
    (tmp_path / "blind.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    with pytest.raises(ValueError):
        validate_dataset(tmp_path)
