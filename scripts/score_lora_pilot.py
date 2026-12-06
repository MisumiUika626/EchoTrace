"""Open predictions only after a persisted seed decision and completion/resource stop."""
import hashlib,json,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sklearn.metrics import f1_score,confusion_matrix,precision_recall_fscore_support
from experiments.small_models.lora_pilot import render_view,legacy_request_rows
from scripts.compare_social_pools import pool_for_classes,FUNCTION_ACTS
from experiments.small_models.short_corpus import eligible_entries
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
def read(n):return json.loads((R/n).read_text())
def save(n,v):(R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def stats(xs):
    return {'n':len(xs),'p50_ms':float(np.median(xs)) if xs else None,'p95_ms':float(np.percentile(xs,95)) if xs else None}
def metrics(rows,preds,internal=True):
    field='internal' if internal else 'external';allowed='internal_allowed' if internal else 'allowed';labels=list(range(8 if internal else 5))
    pp=[preds[r['id']][field] for r in rows];ss=[(r,p) for r,p in zip(rows,pp) if len(r[allowed])==1];truth=[r[allowed][0] for r,p in ss];pred=[-1 if p is None else p for r,p in ss]
    precision,recall,_,support=precision_recall_fscore_support(truth,pred,labels=labels,zero_division=0)
    tasks=[r for r in rows if str(r.get('request_status','')).startswith('pending') and set(r['internal_allowed'])<={5,6,7}]
    if rows and 'probe_group' not in rows[0]:
        audit=json.loads((R.parent/'2026-12-03-public-round/request-evaluation-audit.json').read_text())
        tasks=legacy_request_rows(rows,audit['corrections'])
    social=[r for r in rows if r.get('social_short_sufficient')]
    families=defaultdict(list)
    for r,p in zip(rows,pp):families[r['family']].append(p in r[allowed])
    return {'n':len(rows),'allowed_hits':sum(p in r[allowed] for r,p in zip(rows,pp)),'single_n':len(ss),'macro_f1':float(f1_score(truth,pred,labels=labels,average='macro',zero_division=0)),'confusion_labels':labels+[-1],'confusion':confusion_matrix(truth,pred,labels=labels+[-1]).tolist(),'per_class':{str(i):{'precision':float(precision[i]),'recall':float(recall[i]),'support':int(support[i])} for i in labels},'output_distribution':dict(Counter(str(p) for p in pp)),'parse_failure_ids':[r['id'] for r in rows if preds[r['id']]['error']], 'explicit_request_n':len(tasks),'request_social_misaccept_ids':[r['id'] for r in tasks if preds[r['id']]['external'] in (1,2,3,4)],'social_short_n':len(social),'social_reject_ids':[r['id'] for r in social if preds[r['id']]['external'] in (None,0)],'family_n':len(families),'all_correct_family_n':sum(all(v) for v in families.values()),'multi_case_family_n':sum(len(v)>1 for v in families.values()),'multi_case_all_correct_family_n':sum(len(v)>1 and all(v) for v in families.values()),'groups':{g:sum(preds[r['id']][field] in r[allowed] for r in rows if r.get('probe_group','old')==g) for g in sorted({r.get('probe_group','old') for r in rows})}}
def compare(rows,a,b):
    fixed=[r for r in rows if a[r['id']]['internal'] in r['internal_allowed'] and b[r['id']]['internal'] not in r['internal_allowed']]
    broken=[r for r in rows if a[r['id']]['internal'] not in r['internal_allowed'] and b[r['id']]['internal'] in r['internal_allowed']]
    fam=defaultdict(lambda:{'fixed':[],'new_errors':[]})
    for r in fixed:fam[r['family']]['fixed'].append(r['id'])
    for r in broken:fam[r['family']]['new_errors'].append(r['id'])
    return {'fixed_ids':[r['id'] for r in fixed],'new_error_ids':[r['id'] for r in broken],'net':len(fixed)-len(broken),'fixed_families':len({r['family'] for r in fixed}),'by_family':dict(fam)}
def candidate_diagnostics(corpus,allowed_codes,predicted_code,text):
    social=[c for c in allowed_codes if c in (1,2,3,4)]
    def before(classes):
        found={}
        for code in classes:
            for function,act in FUNCTION_ACTS.get(code,[]):
                d={'intent':'casual','function':function,'partner_act':act,'response_need':'acknowledge'}
                for row in eligible_entries(corpus,d):found[row['id']]=row
        return list(found.values())
    functions={fun for c in social for fun,act in FUNCTION_ACTS[c]}
    raw=sum(row['function'] in functions for row in corpus)
    allowed_before=before(social);allowed_after=pool_for_classes(corpus,social,text)
    correct=predicted_code in allowed_codes
    predicted_before=before([predicted_code]) if predicted_code in (1,2,3,4) else []
    predicted_after=pool_for_classes(corpus,[predicted_code],text) if predicted_code in (1,2,3,4) else []
    return {'allowed_function_raw_corpus_n':raw,'allowed_function_before_conditions_n':len(allowed_before),
        'allowed_function_after_conditions_n':len(allowed_after),'predicted_function_before_conditions_n':len(predicted_before),
        'actual_candidate_n':len(predicted_after),'classification_excluded_allowed_function':bool(social) and not correct,
        'correct_function_condition_filter_loss':correct and bool(predicted_before) and not predicted_after,
        'corpus_missing_for_allowed_functions':bool(social) and raw==0}

def main():
    decision=read('seed-decision.json')
    assert decision.get('status') in ('formal_complete','resource_stop'), 'predictions remain embargoed'
    if not decision.get('probe_predictions_opened'):
        save('seed-decision-pre-unseal.json',decision)
        decision['probe_predictions_opened']=True
        decision['unsealed_epoch']=time.time()
        save('seed-decision.json',decision)
    methods=['C1','Q0']+[f'Q1-seed{s}' for s in decision.get('completed_seeds',[])]
    predictions={m:{p['id']:p for p in map(json.loads,(R/'sealed-baselines'/f'{m}.jsonl').read_text().splitlines())} for m in methods}
    probes=read('probes.json');old=read('old54.json');rows=probes+old
    assert all(len(v)==118 for v in predictions.values())
    result={'annotation':'AI prelabels; all human review pending','probe64':{m:{'internal8':metrics(probes,v),'external5':metrics(probes,v,False)} for m,v in predictions.items()},'old54_external5':{m:metrics(old,v,False) for m,v in predictions.items()},'comparisons':{},'C0_historic':{'old54_external_hits':42,'macro_f1':.808,'request_misaccepts':2,'request_n':14,'scope':'prior report only, not re-run'}}
    for m in methods:
        if m!='C1':result['comparisons'][m+'-vs-C1']=compare(probes,predictions[m],predictions['C1'])
        if m.startswith('Q1'):result['comparisons'][m+'-vs-Q0']=compare(probes,predictions[m],predictions['Q0'])
    cache=read('embedding-cache.json');vectors=cache['vectors'];views=read('prepared-inputs.json');corpus=json.loads(Path('tests/fixtures/short_corpus/v1/corpus.json').read_text())
    key=lambda t:hashlib.sha256(t.encode()).hexdigest()
    draftrecords=[];lookup={}
    for m in methods:
        for row in rows:
            p=predictions[m][row['id']];view=views[row['id']];current=view['current']['text'];start=time.perf_counter()
            code=p['external'];pool=pool_for_classes(corpus,[code],current) if code in (1,2,3,4) else []
            query=vectors[key(render_view(view))]
            scored=sorted([{'id':c['id'],'text':c['text'],'similarity':float(np.dot(query,vectors[key(cache['candidate_documents'][c['id']])]))} for c in pool],key=lambda x:(-x['similarity'],x['id']))
            lookupms=(time.perf_counter()-start)*1000;embeddingms=cache['timings_ms'][key(render_view(view))] if scored and m!='C1' else 0
            oracle=pool_for_classes(corpus,[x for x in row['allowed'] if x in (1,2,3,4)],current)
            rec={**p,'input_view':view,'candidates':scored,'final_draft':scored[0]['text'] if scored else None,'selected_id':scored[0]['id'] if scored else None,'oracle_function_candidate_n':len(oracle),**candidate_diagnostics(corpus,row['allowed'],code,current),'lookup_ms':lookupms,'additional_query_embedding_ms':embeddingms,'composed_e2e_ms':p['ms']+lookupms+embeddingms,'path':'draft' if scored else 'pending','human_review':'pending','naturalness':'not_assessed'}
            draftrecords.append(rec);lookup[(m,row['id'])]=rec
    result['drafts']={m:{'probe64_draft_n':sum(d['cohort']=='probe64' and d['path']=='draft' for d in draftrecords if d['method']==m),'probe64_pending_n':sum(d['cohort']=='probe64' and d['path']=='pending' for d in draftrecords if d['method']==m),'probe64_drafts_from_wrong_class_n':sum(d['cohort']=='probe64' and d['path']=='draft' and d['internal'] not in next(r for r in probes if r['id']==d['id'])['internal_allowed'] for d in draftrecords if d['method']==m),'willing_to_send_n':None,'human_review':'pending'} for m in methods}
    result['latencies']={m:{'classifier_all118':stats([p['ms'] for p in predictions[m].values()]),**{f'composed_{path}_probe64':stats([d['composed_e2e_ms'] for d in draftrecords if d['method']==m and d['path']==path and d['cohort']=='probe64']) for path in ('draft','pending')}} for m in methods}
    (R/'predictions.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in draftrecords))
    disagreements=[r['id'] for r in probes if len({predictions[m][r['id']]['internal'] for m in methods})>1]
    agreed=[rid for rid in read('input-protocol.json')['review_sample_priority'] if rid not in disagreements][:8]
    selected=disagreements+agreed;reviewkey={};lines=['# 匿名草稿复核（待人工）','', '所有分歧案例＋预定哈希顺序前8条一致案例。模型身份见单独key；AI预标注不是人工金标准。','', '逐项填写：愿意直接发／能懂但生硬／不合适；漏接、无依据、越权另记。待处理路径不代表请求已解决。','']
    for i,rid in enumerate(selected):
        r=next(r for r in probes if r['id']==rid);lines+=['## R%02d'%(i+1),'','原上下文：','']+[('我' if x['role']=='me' else '对方')+'：'+x['text']+'  ' for x in r['messages']]
        lines+=['','未发送草稿：'+(r['draft'] or '无'),'']
        variants=defaultdict(list)
        for m in methods:variants[lookup[(m,rid)]['final_draft'] or '【待处理：没有输出草稿】'].append(m)
        variants=sorted(variants.items(),key=lambda kv:hashlib.sha256((rid+kv[0]).encode()).hexdigest())
        for j,(draft,ms) in enumerate(variants):
            variant=f'R{i+1:02d}-{chr(65+j)}';reviewkey[variant]={'id':rid,'methods':ms};lines+=[f'- {variant}：{draft}；人工评价：待填']
        lines+=['']
    (R/'human-review.md').write_text('\n'.join(lines)+'\n');save('human-review-key.json',reviewkey)
    result['review']={'disagreement_case_n':len(disagreements),'agreement_case_n':len(agreed),'review_case_n':len(selected),'variant_n':len(reviewkey),'status':'pending'}
    save('metrics.json',result)
    print(json.dumps({'probe64':{m:v['internal8']['allowed_hits'] for m,v in result['probe64'].items()},'comparisons':result['comparisons'],'drafts':result['drafts'],'latencies':result['latencies'],'review':result['review']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
