"""Re-arm only unused cumulative allowance after a confirmed process interruption."""
import json,time,os,shutil
from pathlib import Path
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot');E=R/'extensions/2026-12-04-seed11'
def read(p):return json.loads(p.read_text())
def main():
    # Only this experiment's model processes prevent a restart; no unrelated processes touched.
    import subprocess
    found=subprocess.run(['pgrep','-af','scripts/(finish_lora_runs|run_lora_pilot.py train)'],capture_output=True,text=True)
    if found.returncode==0:raise RuntimeError('training still alive; do not start a duplicate')
    b=read(R/'runtime-budget.json');d=read(R/'seed-decision.json')
    assert b.get('accounting')=='active_monotonic' and d.get('active_budget_policy')
    assert d.get('completed_seeds')==[] and d['planned_seeds']==[11]
    runtime=read(R/b['active_runtime_file'])
    spent=runtime['elapsed_seconds']+(0 if runtime['final'] else 5)
    prior=b['prior_charged_seconds']+spent;remaining=7200-prior
    if remaining<=0:raise TimeoutError('cumulative120minute model runtime exhausted')
    index=int(b['active_runtime_file'].split('active-attempt')[1].split('-')[0])+1
    archive=E/f'active-attempt{index-1}-interrupted';archive.mkdir(exist_ok=False)
    for name in ('runtime-budget.json','seed-decision.json','extension-run.log', 'q1-seed11-run.log','Q1-seed11-progress.json'):
        if (R/name).exists():shutil.copyfile(R/name,archive/name)
    b.update(start_epoch=time.time(),start_monotonic=time.monotonic(),budget_seconds=remaining,prior_charged_seconds=prior,active_runtime_file=f'extensions/2026-12-04-seed11/active-attempt{index}-runtime.json')
    d.update(status='planned',active_resume_number=index-1);d.pop('failure',None)
    (R/'runtime-budget.json').write_text(json.dumps(b,indent=2)+'\n');(R/'seed-decision.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    (archive/'runtime-charge.json').write_text(json.dumps({'charged_attempt_seconds':spent,'total_charged_prior_seconds':prior,'remaining_seconds':remaining,'checkpoint_will_resume':(R/'Q1-seed11-resume.pt').exists()},indent=2)+'\n')
    print('resume from saved update, remaining active seconds',round(remaining,2))
if __name__=='__main__':main()
