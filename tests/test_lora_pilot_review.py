import json,sys,time,subprocess
from pathlib import Path
import pytest
from scripts import score_lora_pilot as scoring
from experiments.small_models import lora_pilot as p


def test_legacy_group_hits_sum_matches_total():
    rows=[{'id':'x','family':'f','allowed':[1],'internal_allowed':[1],'social_short_sufficient':True}]
    pred={'x':{'external':1,'internal':1,'error':None}}
    result=scoring.metrics(rows,pred,False)
    assert result['groups']=={'old':1}
    assert sum(result['groups'].values())==result['allowed_hits']


def test_candidate_attribution_separates_filter_loss_wrong_function_and_invalid():
    corpus=json.loads(Path('tests/fixtures/short_corpus/v1/corpus.json').read_text())
    correct=scoring.candidate_diagnostics(corpus,[2],2,'我先走了')
    assert correct['correct_function_condition_filter_loss']
    assert correct['allowed_function_before_conditions_n']>0 and correct['allowed_function_after_conditions_n']==0
    for wrong in [1,None]:
        diag=scoring.candidate_diagnostics(corpus,[2],wrong,'我先走了')
        assert diag['classification_excluded_allowed_function']
        assert not diag['correct_function_condition_filter_loss']
    empty=scoring.candidate_diagnostics([],[2],2,'再见')
    assert empty['corpus_missing_for_allowed_functions']
    assert not empty['correct_function_condition_filter_loss']


def test_shared_stage_watchdog_kills_at_remaining_deadline(tmp_path):
    budget=tmp_path/'budget.json'
    budget.write_text(json.dumps({'start_epoch':time.time(),'budget_seconds':.15}))
    with pytest.raises(subprocess.TimeoutExpired):
        p.budgeted_subprocess([sys.executable,'-c','import time;time.sleep(5)'],budget)
    events=[json.loads(line) for line in (tmp_path/'stage-watchdog-events.jsonl').read_text().splitlines()]
    assert events[-1]['outcome']=='timeout'


def test_expired_budget_never_starts_child(tmp_path,monkeypatch):
    budget=tmp_path/'budget.json';budget.write_text(json.dumps({'start_epoch':time.time()-5,'budget_seconds':1}))
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:pytest.fail('expired child was started'))
    with pytest.raises(TimeoutError):p.budgeted_subprocess(['never-start'],budget)


def test_extension_uses_additional_120_minute_budget_instead_of_old_hour():
    assert p.remaining_budget_seconds({'start_epoch':100,'budget_seconds':7200},now=3700)==3600


def test_opened_probes_require_explicit_extension_and_fixed_seed_authorization():
    decision={'status':'planned','probe_predictions_opened':True,'planned_seeds':[11],'post_unseal_extension':True}
    with pytest.raises(ValueError):p.validate_training_authorization(decision,None)
    auth={'source':'explicit_user_reply','additional_budget_seconds':7200,'allowed_seeds':[11],'post_unseal_extension_authorized':True}
    p.validate_training_authorization(decision,auth)
    with pytest.raises(ValueError):p.validate_training_authorization({**decision,'planned_seeds':[11,29]},auth)
