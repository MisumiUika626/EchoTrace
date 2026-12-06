"""Execute only predeclared affordable seeds, with a hard remaining wall timeout."""
import json,subprocess,time,sys,traceback,os,threading
from pathlib import Path
from experiments.small_models.lora_pilot import remaining_budget_seconds,validate_training_authorization
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
def read(n):return json.loads((R/n).read_text())
def save(v):(R/'seed-decision.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    d=read('seed-decision.json')
    validate_training_authorization(d,read(d['authorization_file']) if d.get('authorization_file') else None)
    budget=read('runtime-budget.json')
    heartbeat_stop=threading.Event();attempt_start=time.monotonic()
    def heartbeat(final=False):
        if not budget.get('active_runtime_file'):return
        path=R/budget['active_runtime_file'];tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'elapsed_seconds':time.monotonic()-attempt_start,'last_monotonic':time.monotonic(),'last_epoch':time.time(),'final':final},indent=2)+'\n');os.replace(tmp,path)
    def monitor():
        heartbeat()
        while not heartbeat_stop.wait(1):heartbeat()
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    for seed in d['planned_seeds']:
        try:
            available=remaining_budget_seconds(budget)-5
            if available<=0:raise TimeoutError('authorized budget expired before starting model worker')
            with (R/f'q1-seed{seed}-run.log').open('w') as log:
                result=subprocess.run([sys.executable,'scripts/run_lora_pilot.py','train','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'ECHOTRACE_LORA_BUDGET_WORKER':'1'},timeout=available)
            if result.returncode:raise RuntimeError(f'training process exit {result.returncode}; see preserved log')
            predictions=(R/'sealed-baselines'/f'Q1-seed{seed}.jsonl').read_text().splitlines()
            assert len(predictions)==118
            d['completed_seeds'].append(seed);save(d)
        except Exception as exc:
            heartbeat_stop.set();thread.join();heartbeat(True)
            d['status']='resource_stop';d['failure']={'seed':seed,'type':type(exc).__name__,'message':str(exc)};save(d);raise
    heartbeat_stop.set();thread.join();heartbeat(True)
    d['status']='formal_complete';d['finished_epoch']=time.time();d['active_attempt_seconds']=time.monotonic()-attempt_start;save(d)
if __name__=='__main__':main()
