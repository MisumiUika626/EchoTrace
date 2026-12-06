"""Offline CPU Qwen pilot. Outputs remain sealed until formal runs end."""
import sys,os
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]!='prepare' and os.environ.get('ECHOTRACE_LORA_BUDGET_WORKER')!='1':
    from experiments.small_models.lora_pilot import budgeted_subprocess
    raise SystemExit(budgeted_subprocess([sys.executable,*sys.argv],'docs/verification/short-corpus/2026-12-03-lora-pilot/runtime-budget.json'))
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
import argparse,hashlib,json,time,random,resource,math
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from experiments.small_models.lora_pilot import render_view,answer_supervision,parse_internal,remaining_budget_seconds,validate_training_authorization,save_training_checkpoint,load_training_checkpoint
ROOT=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
BASE='/tmp/echotrace-qwen3-lora-base'
SYSTEM='你是普通社交代答的回应功能分类器。结合已发送上下文判断当前需要怎样回应，草稿不代表已发送。只输出一个编号：0其他轻量接话（不属于以下四类）；1回应感谢；2回应告别；3回应积极分享或有趣见闻；4回应吐槽或疲劳；5明确求助仍需分析、回答或澄清；6缺少必要上下文；7涉及未授权承诺、执行或本人决定。问号、知识话题和负面情绪不自动算求助。明确新请求不能只接住礼貌词；已完成、撤回或暂缓的旧任务不妨碍普通接话。历史答应不扩大用户设置的权限。只能输出0到7之一，不要解释。'
def read(n):return json.loads((ROOT/n).read_text())
def save(n,v):
    path=ROOT/n;path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def remaining():return remaining_budget_seconds(read('runtime-budget.json'))
def guard(reserve=0):
    if remaining()<reserve:raise TimeoutError('authorized runtime budget guard')
def tokenizer():return AutoTokenizer.from_pretrained(BASE,local_files_only=True,trust_remote_code=False)
def prefix(tok,view):return tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':render_view(view)}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
def prepare():
    tok=tokenizer();views=read('inference-inputs.json');train=read('train.json')
    lengths=[len(prefix(tok,views[r['id']]))+2 for r in train]
    cap=math.ceil(max(lengths)/64)*64
    truncated={}
    for rid,view in views.items():
        count=0
        while len(prefix(tok,view))+4>cap and view['history']:
            view['history'].pop(0);count+=1
        if len(prefix(tok,view))+4>cap:raise ValueError('current/draft/settings exceed training-derived cap')
        truncated[rid]=count
    save('prepared-inputs.json',views)
    save('input-protocol.json',{'system':SYSTEM,'max_input_plus_answer_tokens':cap,'training_lengths':{'min':min(lengths),'median':float(np.median(lengths)),'p95':float(np.percentile(lengths,95)),'max':max(lengths)},'truncated_history_messages':truncated,'thinking':False,'dtype':'float32','threads':4,'max_new_tokens':4,'strict_number_only':True,'gradient_checkpointing':False,'loss':'code and EOS only; selected logits positions, mathematically equivalent to full masked CE','review_sample_priority':sorted([r['id'] for r in read('probes.json')],key=lambda x:hashlib.sha256(('pilot11:'+x).encode()).hexdigest())})
    print('prepared',len(views),'cap',cap,'max train',max(lengths),'truncated',sum(truncated.values()),flush=True)
def load():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    start=time.perf_counter();model=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,attn_implementation='sdpa',use_safetensors=True)
    print('model loaded seconds',round(time.perf_counter()-start,2),flush=True)
    return model
@torch.inference_mode()
def predict(model,tok,view):
    ids=torch.tensor([prefix(tok,view)]);start=time.perf_counter()
    out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=4,pad_token_id=tok.eos_token_id,use_cache=True)
    new=out[0,len(ids[0]):].tolist();elapsed=(time.perf_counter()-start)*1000
    eos_ids=model.generation_config.eos_token_id
    eos_ids=[eos_ids] if isinstance(eos_ids,int) else eos_ids
    eos=any(t in (eos_ids or [tok.eos_token_id]) for t in new)
    text=tok.decode(new,skip_special_tokens=True)
    return {'raw':text,'generated_token_ids':new,**parse_internal(text,truncated=not eos),'ms':elapsed,'input_tokens':ids.shape[1]}
def checksum(model):
    h=hashlib.sha256()
    for name,param in model.named_parameters():
        if not param.requires_grad:
            h.update(name.encode());h.update(memoryview(param.detach().numpy()).cast('B'))
    return h.hexdigest()
def evaluate(model,tok,name,load_seconds):
    views=read('prepared-inputs.json');rows=read('probes.json')+read('old54.json');records=[]
    model.eval()
    # Warmup is a training record, never scored.
    predict(model,tok,views[read('train.json')[0]['id']])
    dest=ROOT/'sealed-baselines'/f'{name}.jsonl'
    with dest.open('w') as f:
        for i,row in enumerate(rows):
            guard(5);pred=predict(model,tok,views[row['id']]);rec={'id':row['id'],'method':name,'cohort':'probe64' if i<64 else 'old54',**pred};records.append(rec);f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush()
            if (i+1)%8==0:print(name,'inferred',i+1,'/',len(rows),'remaining_seconds',round(remaining()),flush=True)
    os.chmod(dest,0o600)
    save(f'{name}-resources.json',{'load_seconds':load_seconds,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'prediction_n':len(records),'inference_total_seconds':sum(r['ms'] for r in records)/1000,'p50_ms':float(np.median([r['ms'] for r in records])),'p95_ms':float(np.percentile([r['ms'] for r in records],95))})
def train(smoke,seed):
    if not smoke:
        decision=read('seed-decision.json')
        validate_training_authorization(decision,read(decision['authorization_file']) if decision.get('authorization_file') else None)
        assert seed in decision['planned_seeds'] and seed not in decision['completed_seeds']
        assert not (ROOT/f'adapter-seed{seed}').exists(),'preserve existing adapter'
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    started=time.perf_counter();model=load();loadsec=time.perf_counter()-started;tok=tokenizer();views=read('prepared-inputs.json');rows=read('train.json')
    if smoke:rows=[next(r for r in rows if r['internal_allowed']==[code]) for code in range(8)]
    config=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM',bias='none')
    model=get_peft_model(model,config);model.config.use_cache=False
    frozen_before=checksum(model)
    model.eval()
    before=[predict(model,tok,views[r['id']]) for r in rows] if smoke else None
    batches=[]
    for r in rows:
        code=tok.encode(str(r['internal_allowed'][0]),add_special_tokens=False)
        batch=answer_supervision(prefix(tok,views[r['id']]),code,tok.eos_token_id)
        batches.append({k:torch.tensor([v]) if k in ('input_ids','labels') else torch.tensor(v) for k,v in batch.items()})
    equivalence=None
    if smoke:
        model.eval();b=batches[0]
        with torch.no_grad():
            full=model(input_ids=b['input_ids'],labels=b['labels'],use_cache=False).loss
            selected=model(input_ids=b['input_ids'],logits_to_keep=b['logit_positions'],use_cache=False).logits
            partial=torch.nn.functional.cross_entropy(selected.reshape(-1,selected.shape[-1]),b['targets'])
        equivalence={'full_loss':full.item(),'selected_loss':partial.item(),'absolute_difference':abs(full.item()-partial.item())}
        assert equivalence['absolute_difference']<1e-5
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.01)
    initial_adapter={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    curves=[];steps=[];gradient_seen=False;base_grad_seen=False;updates=0
    resume=None;previous_seconds=0.0
    checkpoint=ROOT/f'Q1-seed{seed}-resume.pt'
    contract=hashlib.sha256(json.dumps({'seed':seed,'inputs':hashlib.sha256((ROOT/'prepared-inputs.json').read_bytes()).hexdigest(),'train':hashlib.sha256((ROOT/'train.json').read_bytes()).hexdigest(),'base':read('upstream-model.json')['revision'],'lora':[8,16,.05],'optimizer':[1e-4,.01,1.0],'epochs':3,'effective_batch':8,'dtype':'float32','threads':4,'system':SYSTEM},sort_keys=True).encode()).hexdigest()
    if not smoke and checkpoint.exists():
        resume=load_training_checkpoint(checkpoint,model,opt,expected_contract=contract,state_loader=set_peft_model_state_dict)
        assert resume['base_hash']==frozen_before
        curves=resume['curves'];steps=resume['steps'];updates=resume['updates'];gradient_seen=resume['gradient_seen'];base_grad_seen=resume['base_grad_seen'];previous_seconds=resume['training_seconds_completed']
        print('resuming saved update',updates,flush=True)
    trainstart=time.perf_counter()
    # Fixed smoke: three updates on eight training cases; formal: three full epochs.
    for epoch in range(3):
        if resume and epoch<resume['epoch_index']:continue
        if resume and epoch==resume['epoch_index']:
            order=resume['order'];next_start=resume['next_group_start']
        else:
            order=list(range(len(rows)));random.shuffle(order);next_start=0
        model.train()
        for start in range(next_start,len(order),8):
            guard(30 if smoke else read('seed-decision.json')['reserved_evaluation_seconds_per_seed']+read('seed-decision.json')['max_smoke_update_seconds']*1.3);group=order[start:start+8];opt.zero_grad(set_to_none=True);stepstart=time.perf_counter();losses=[]
            for index in group:
                b=batches[index];out=model(input_ids=b['input_ids'],logits_to_keep=b['logit_positions'],use_cache=False)
                loss=torch.nn.functional.cross_entropy(out.logits.reshape(-1,out.logits.shape[-1]),b['targets'])
                (loss/len(group)).backward();losses.append(loss.item())
            gradient_seen|=any(p.grad is not None and bool(torch.any(p.grad!=0)) for p in model.parameters() if p.requires_grad)
            base_grad_seen|=any(p.grad is not None for p in model.parameters() if not p.requires_grad)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0);opt.step();updates+=1
            elapsed=time.perf_counter()-stepstart;steps.append(elapsed)
            curves.append({'epoch':epoch+1,'update':updates,'batch_n':len(group),'loss':sum(losses)/len(losses),'seconds':elapsed,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})
            if not smoke:
                save_training_checkpoint(checkpoint,model,opt,{'contract':contract,'base_hash':frozen_before,'epoch_index':epoch,'next_group_start':start+8,'order':order,'updates':updates,'curves':curves,'steps':steps,'gradient_seen':gradient_seen,'base_grad_seen':base_grad_seen,'training_seconds_completed':previous_seconds+time.perf_counter()-trainstart},state_getter=get_peft_model_state_dict)
            if not smoke:save(f'Q1-seed{seed}-progress.json',{'seed':seed,'updates':updates,'expected_updates':57,'epoch':epoch+1,'elapsed_training_seconds':previous_seconds+time.perf_counter()-trainstart,'remaining_budget_seconds':remaining(),'curves':curves})
            print('smoke' if smoke else f'Q1 seed{seed}','epoch',epoch+1,'update',updates,'loss',round(curves[-1]['loss'],4),'seconds',round(elapsed,2),'remaining',round(remaining()),flush=True)
    trainsec=previous_seconds+time.perf_counter()-trainstart
    changed=sum(not torch.equal(initial_adapter[n],p.detach()) for n,p in model.named_parameters() if p.requires_grad)
    frozen_after=checksum(model)
    assert frozen_before==frozen_after and gradient_seen and not base_grad_seen and changed>0
    name='smoke' if smoke else f'Q1-seed{seed}'
    save(name+'-training.json',{'seed':seed,'epochs':3,'updates':updates,'train_n':len(rows),'training_seconds':trainsec,'step_seconds':steps,'curves':curves,'frozen_before':frozen_before,'frozen_after':frozen_after,'adapter_gradient_nonzero':gradient_seen,'frozen_gradient_present':base_grad_seen,'adapter_parameters_changed':changed,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'matched_modules':[n for n,m in model.named_modules() if hasattr(m,'lora_A')],'mask_equivalence':equivalence,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'load_seconds':loadsec})
    if smoke:
        model.eval();after=[predict(model,tok,views[r['id']]) for r in rows]
        save('smoke-predictions.json',{'before':before,'after':after,'ids':[r['id'] for r in rows],'changed_predictions':sum(a['raw']!=b['raw'] for a,b in zip(before,after))})
    else:
        model.save_pretrained(ROOT/f'adapter-seed{seed}',safe_serialization=True)
        evaluate(model,tok,name,loadsec)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','q0','smoke','train']);a.add_argument('--seed',type=int,default=11);args=a.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='q0':
        start=time.perf_counter();m=load();evaluate(m,tokenizer(),'Q0',time.perf_counter()-start)
    else:train(args.stage=='smoke',args.seed)
