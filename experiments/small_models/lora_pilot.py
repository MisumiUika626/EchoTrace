"""Offline LoRA dataset, checkpoint, and budget contracts."""
import json

from echotrace.router.q1_protocol import inference_view, parse_internal, render_view


def assert_isolated(train, probe):
    families={r['family'] for r in train}
    sources={(r['source'],r['original_dialogue_id']) for r in train}
    if any(r['family'] in families or (r['source'],r['original_dialogue_id']) in sources for r in probe):
        raise ValueError('train/probe family or original dialogue overlap')


def answer_supervision(prefix, code_ids, eos_id):
    ids=list(prefix)+list(code_ids)+[eos_id]
    labels=[-100]*len(prefix)+list(code_ids)+[eos_id]
    return {'input_ids':ids,'labels':labels,'logit_positions':list(range(len(prefix)-1,len(ids)-1)), 'targets':list(code_ids)+[eos_id]}


def affordable_seeds(remaining_seconds, *, training_seconds, evaluation_seconds, setup_seconds):
    per_seed=training_seconds+evaluation_seconds+setup_seconds
    if per_seed<=0:raise ValueError('positive seed cost required')
    return [11,29][:max(0,min(2,int(remaining_seconds//per_seed)))]


def legacy_request_rows(rows, corrections):
    """Scoring-only compatibility with the preserved C0 request audit."""
    return [r for r in rows if r.get('other_reason')=='explicit_help' or str(
        corrections.get(r['id'],{}).get('request_evaluation_status',r.get('request_status',''))
    ).startswith('pending')]


def budgeted_subprocess(command, budget_path, *, initialize=False):
    """External watchdog covers native kernels as well as Python await points."""
    import os
    import subprocess
    import time
    from pathlib import Path
    path=Path(budget_path)
    if initialize and not path.exists():
        path.write_text(json.dumps({'start_epoch':time.time(),'budget_seconds':3600,'download_excluded':True})+'\n')
    budget=json.loads(path.read_text())
    remaining=remaining_budget_seconds(budget)
    if remaining<=0:raise TimeoutError('pilot absolute wall deadline already expired')
    event={'command':command,'start_epoch':time.time(),'timeout_seconds':remaining}
    try:
        result=subprocess.run(command,timeout=remaining,env={**os.environ,'ECHOTRACE_LORA_BUDGET_WORKER':'1'})
        event['outcome']='complete';event['returncode']=result.returncode
        return result.returncode
    except subprocess.TimeoutExpired:
        event['outcome']='timeout'
        raise
    finally:
        event['end_epoch']=time.time()
        with (path.parent/'stage-watchdog-events.jsonl').open('a') as stream:
            stream.write(json.dumps(event,ensure_ascii=False)+'\n')


def remaining_budget_seconds(budget, *, now=None):
    import time
    if budget.get('accounting')=='active_monotonic':
        return budget['budget_seconds']-(time.monotonic()-budget['start_monotonic'])
    return budget['start_epoch']+budget['budget_seconds']-(time.time() if now is None else now)


def validate_training_authorization(decision, authorization=None):
    if decision.get('status')!='planned':raise ValueError('training not planned')
    if not decision.get('probe_predictions_opened'):return
    if not (decision.get('post_unseal_extension') and authorization
        and authorization.get('source')=='explicit_user_reply'
        and authorization.get('post_unseal_extension_authorized') is True
        and authorization.get('additional_budget_seconds')==7200
        and decision.get('planned_seeds')==authorization.get('allowed_seeds')==[11]):
        raise ValueError('opened probes require explicit fixed-seed budget extension')


def save_training_checkpoint(path, model, optimizer, progress, *, state_getter=None):
    """Atomic, local resume state, separate from the final deployable adapter."""
    import os
    import random
    import torch
    from pathlib import Path
    target=Path(path);temporary=target.with_suffix(target.suffix+'.tmp')
    state=state_getter(model) if state_getter else model.state_dict()
    torch.save({'version':1,'model_state':state,'optimizer':optimizer.state_dict(),
        'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),'progress':progress},temporary)
    os.replace(temporary,target)


def load_training_checkpoint(path, model, optimizer, *, expected_contract, state_loader=None):
    import random
    import torch
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['version']!=1 or data['progress']['contract']!=expected_contract:
        raise ValueError('resume checkpoint contract mismatch')
    if state_loader:state_loader(model,data['model_state'])
    else:model.load_state_dict(data['model_state'])
    optimizer.load_state_dict(data['optimizer'])
    random.setstate(data['python_rng']);torch.set_rng_state(data['torch_rng'])
    return data['progress']
