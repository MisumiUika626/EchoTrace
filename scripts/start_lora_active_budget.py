"""User-approved switch to cumulative actual runtime, excluding session downtime."""
import json,time,hashlib,shutil
from pathlib import Path
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot');E=R/'extensions/2026-12-04-seed11'
def read(p):return json.loads(p.read_text())
def main():
    assert not (E/'active-budget-started.json').exists(),'do not reset active allowance'
    for n in ('runtime-budget.json','seed-decision.json','extension-run.log'):
        shutil.copyfile(R/n,E/('before-active-'+n))
    completed=sum(read(E/n/'Q1-seed11-progress.json')['elapsed_training_seconds'] for n in ('attempt1-interrupted','attempt2-interrupted'))
    # Unknown initialization and interrupted partial steps charged conservatively, not silently free.
    prior=completed+2*60+2*180+5
    allowance=7200-prior
    frozen=read(R/'pre-result-fingerprints.json');assert all(hashlib.sha256((R/n).read_bytes()).hexdigest()==v for n,v in frozen.items())
    auth={'source':'explicit_user_reply','reply':'按实际运行累计，继续剩余额度（推荐）','additional_budget_seconds':7200,'allowed_seeds':[11],'post_unseal_extension_authorized':True,'accounting':'actual_model_process_runtime_excluding_session_downtime','completed_update_runtime_seconds':completed,'conservative_setup_and_partial_reserve_seconds':485,'prior_charged_seconds':prior}
    (E/'active-budget-authorization.json').write_text(json.dumps(auth,ensure_ascii=False,indent=2)+'\n')
    budget={'start_epoch':time.time(),'start_monotonic':time.monotonic(),'budget_seconds':allowance,'accounting':'active_monotonic','authorized_total_seconds':7200,'prior_charged_seconds':prior,'active_runtime_file':'extensions/2026-12-04-seed11/active-attempt1-runtime.json','authorization_file':'extensions/2026-12-04-seed11/active-budget-authorization.json'}
    (R/'runtime-budget.json').write_text(json.dumps(budget,indent=2)+'\n')
    decision=read(R/'seed-decision.json');decision.update(status='planned',planned_seeds=[11],completed_seeds=[],post_unseal_extension=True,authorization_file=budget['authorization_file'],active_budget_policy=True,reason='User explicitly switched120minute allowance to cumulative model process runtime; prior1354.78s charged conservatively, interrupted downtime excluded, same fixed seed11config')
    decision.pop('failure',None);(R/'seed-decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2)+'\n')
    (E/'active-budget-started.json').write_text(json.dumps({'charged_prior_seconds':prior,'remaining_seconds':allowance,'start_monotonic':budget['start_monotonic'],'start_epoch':budget['start_epoch']},indent=2)+'\n')
    print('charged prior seconds',round(prior,2),'remaining active seconds',round(allowance,2))
if __name__=='__main__':main()
