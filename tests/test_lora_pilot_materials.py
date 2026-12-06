"""Pilot data boundary checks; these never read the sealed final test."""
import json
from pathlib import Path
from collections import Counter
from experiments.small_models.lora_pilot import inference_view,render_view,assert_isolated
R=Path(__file__).parents[1]/'docs/verification/short-corpus/2026-12-03-lora-pilot'
def read(name):return json.loads((R/name).read_text())
def test_fixed_probe_groups_and_public_dialogue_isolation():
    probes=read('probes.json');train=read('train.json')
    assert len(train)==146 and len(probes)==64
    assert Counter(r['probe_group'] for r in probes)=={'ordinary_social':16,'thanks_new_request':16,'history_status':16,'permission':8,'referent':8}
    assert len({r['id'] for r in probes})==64
    assert_isolated(train,probes)
    prior=json.loads((R.parent/'2026-12-03-public-round/dataset.json').read_text())
    assert_isolated(prior,[r for r in probes if r['source']=='CPED'])
    assert sum(r['source']=='CPED' for r in probes)>=16
    assert all(len(r['internal_allowed'])==1 for r in train)
def test_every_shared_input_has_only_whitelisted_fields_and_actual_settings():
    settings=read('user-settings.json');inputs=read('prepared-inputs.json')
    rows=read('train.json')+read('probes.json')+read('old54.json')
    for row in rows:
        view=inputs[row['id']]
        assert view==inference_view(row,settings)
        assert set(view)=={'history','current','draft','settings'}
        assert all(set(m)=={'role','text'} for m in view['history']+[view['current']])
    assert settings['allow_material_analysis'] and not settings['allow_sending']
def test_fingerprints_match_frozen_manifest():
    import hashlib
    manifest=read('data-manifest.json')
    for name,value in manifest['files'].items():
        assert hashlib.sha256((R/name).read_bytes()).hexdigest()==value

def test_historical_request_cohort_retains_prior_metric_audit():
    from experiments.small_models.lora_pilot import legacy_request_rows
    audit=json.loads((R.parent/'2026-12-03-public-round/request-evaluation-audit.json').read_text())
    rows=legacy_request_rows(read('old54.json'),audit['corrections'])
    assert len(rows)==14
    assert {'old-dev-009','paired-pet-5'}<={r['id'] for r in rows}
