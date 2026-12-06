"""Resource-only decision; deliberately never opens probe predictions."""
import json,time,math
from pathlib import Path
from experiments.small_models.lora_pilot import affordable_seeds
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
def read(n):return json.loads((R/n).read_text())
def run():
    assert not (R/'seed-decision.json').exists(), 'decision is immutable after creation'
    smoke=read('smoke-training.json');length=read('smoke-length-plan.json');q0=read('Q0-resources.json');budget=read('runtime-budget.json')
    remaining=3600-(time.time()-budget['start_epoch'])
    step=max(smoke['step_seconds']);mult=length['conservative_length_multiplier']
    train=step*length['formal_updates_per_seed']*mult
    evaluation=q0['inference_total_seconds']*1.2
    setup=45+q0['load_seconds']
    seeds=affordable_seeds(remaining,training_seconds=train,evaluation_seconds=evaluation,setup_seconds=setup)
    p={'status':'planned' if seeds else 'resource_stop','decision_epoch':time.time(),'remaining_seconds_at_decision':remaining,'planned_seeds':seeds,'completed_seeds':[],'max_smoke_update_seconds':step,'length_multiplier_including_20pct_margin':mult,'estimated_training_seconds_per_seed':train,'reserved_evaluation_seconds_per_seed':evaluation,'reserved_setup_seconds_per_seed':setup,'estimated_total_seconds_per_seed':train+evaluation+setup,'formal_updates_per_seed':length['formal_updates_per_seed'],'peak_smoke_rss_mib':smoke['peak_rss_mib'],'probe_predictions_opened':False,'reason':'largest measured update scaled by training/smoke length ratio and20% margin; reserve full118 inference plus20% and setup; one fixed configuration, no probe-dependent changes'}
    (R/'seed-decision.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(p,ensure_ascii=False,indent=2))
if __name__=='__main__':run()
