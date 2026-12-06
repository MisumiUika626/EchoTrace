import asyncio,hashlib,json,time,os,resource
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.small_models.lora_pilot import render_view
from experiments.small_models.public_experiment import fit_linear
from scripts.diagnose_social_bottlenecks import AuditClient
from scripts.benchmark_reply_router import model_identity
from scripts.compare_social_pools import pool_for_classes
from experiments.small_models.short_corpus import retrieval_document
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
def read(n):return json.loads((R/n).read_text())
def save(n,v):(R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def unit(v):
    x=np.asarray(v,dtype=float);return (x/max(np.linalg.norm(x),1e-15)).tolist()
async def run():
    if not (R/'runtime-budget.json').exists():save('runtime-budget.json',{'start_epoch':time.time(),'budget_seconds':3600,'download_excluded':True})
    start=time.perf_counter();models=await model_identity();client=AuditClient()
    # Restrict lifetime of embedding residency; do not stop the Ollama service.
    original=client._post
    async def post(path,payload):return await original(path,{**payload,'keep_alive':'30s'})
    client._post=post
    views=read('prepared-inputs.json');train=read('train.json');test=read('probes.json')+read('old54.json');vectors={};timings={}
    def key(t):return hashlib.sha256(t.encode()).hexdigest()
    async def encode(texts):
        missing=list(dict.fromkeys(t for t in texts if key(t) not in vectors))
        if missing:
            t=time.perf_counter();vv=await client.embed(missing);elapsed=(time.perf_counter()-t)*1000
            for text,v in zip(missing,vv):vectors[key(text)]=unit(v);timings[key(text)]=elapsed/len(missing)
        return np.array([vectors[key(t)] for t in texts])
    for i in range(0,len(train),8):
        await encode([render_view(views[r['id']]) for r in train[i:i+8]])
        print('C1 encoded training',min(i+8,len(train)),flush=True)
    with threadpool_limits(limits=1):
        model,info=fit_linear(await encode([render_view(views[r['id']]) for r in train]),[r['internal_allowed'] for r in train],seed=11,weighted=False)
    save('C1-model.json',{'classes':model.classes_.tolist(),'coef':model.coef_.tolist(),'intercept':model.intercept_.tolist(),'fit':info,'models':models})
    # Single query per call yields observable per-record embedding timings.
    records=[]
    with (R/'sealed-baselines/C1.jsonl').open('w') as out:
        for i,r in enumerate(test):
            text=render_view(views[r['id']]);v=await encode([text]);t=time.perf_counter();scores=model.decision_function(v)[0];code=int(model.classes_[int(np.argmax(scores))]);head=(time.perf_counter()-t)*1000
            rec={'id':r['id'],'method':'C1','cohort':'probe64' if i<64 else 'old54','internal':code,'external':code if code in (1,2,3,4) else 0,'raw':str(code),'error':None,'ms':timings[key(text)]+head,'embedding_ms':timings[key(text)],'head_ms':head,'scores':scores.tolist()}
            records.append(rec);out.write(json.dumps(rec,ensure_ascii=False)+'\n')
            if (i+1)%16==0:print('C1 inferred',i+1,flush=True)
    os.chmod(R/'sealed-baselines/C1.jsonl',0o600)
    # Cache candidate vectors now, before Qwen occupies CPU RAM. Identical frozen retrieval for all methods.
    corpus=json.loads(Path('tests/fixtures/short_corpus/v1/corpus.json').read_text())
    docs={c['id']:retrieval_document(c) for c in corpus}
    for i in range(0,len(docs),8):await encode(list(docs.values())[i:i+8])
    save('embedding-cache.json',{'models':models,'vectors':vectors,'timings_ms':timings,'candidate_documents':docs,'scope':'same rendered input used for C1 and Qwen; L2 unit embeddings'})
    save('C1-resources.json',{'total_seconds':time.perf_counter()-start,'fit':info,'peak_client_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'p50_ms':float(np.median([r['ms'] for r in records])),'p95_ms':float(np.percentile([r['ms'] for r in records],95)),'head_p50_ms':float(np.median([r['head_ms'] for r in records])),'embedding_cold_load_cost_included_in_first_training_batch':True})
if __name__=='__main__':
    if os.environ.get('ECHOTRACE_LORA_BUDGET_WORKER')=='1':asyncio.run(run())
    else:
        import sys
        from experiments.small_models.lora_pilot import budgeted_subprocess
        raise SystemExit(budgeted_subprocess([sys.executable,__file__],R/'runtime-budget.json',initialize=True))
