"""Explicit user-authorized seed11 extension; never changes training inputs/config."""
import hashlib,json,shutil,time
from pathlib import Path
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
E=R/'extensions/2026-12-04-seed11'
def read(p):return json.loads(p.read_text())
def main():
    assert not (E/'started.json').exists(),'extension already started; do not overwrite'
    frozen=read(R/'pre-result-fingerprints.json')
    assert all(hashlib.sha256((R/n).read_bytes()).hexdigest()==v for n,v in frozen.items())
    assert not (R/'adapter-seed11').exists()
    E.mkdir(parents=True,exist_ok=True)
    for name in ('seed-decision.json','runtime-budget.json','metrics.json','report.md','predictions.jsonl'):
        dest=E/('before-'+name)
        assert not dest.exists()
        shutil.copyfile(R/name,dest)
    authorization={'source':'explicit_user_reply','reply':'追加120分钟：完成种子11（推荐）','additional_budget_seconds':7200,'allowed_seeds':[11],'post_unseal_extension_authorized':True,'scope':'same146training records,samehyperparameters,prompt,precision;64probesalreadyseen,exploratoryonly;noownfinaltest','client_date':'2026-12-04'}
    (E/'authorization.json').write_text(json.dumps(authorization,ensure_ascii=False,indent=2)+'\n')
    budget={'start_epoch':time.time(),'budget_seconds':7200,'download_excluded':True,'additional_budget':True,'authorization_file':'extensions/2026-12-04-seed11/authorization.json'}
    (R/'runtime-budget.json').write_text(json.dumps(budget,indent=2)+'\n')
    decision=read(E/'before-seed-decision.json')
    decision.update(status='planned',planned_seeds=[11],completed_seeds=[],post_unseal_extension=True,authorization_file=budget['authorization_file'],extension_start_epoch=budget['start_epoch'],reason='User explicitly extended budget120minutes after original resource stop and probe unsealing; fixed one seed11, no input or training changes')
    (R/'seed-decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2)+'\n')
    (E/'started.json').write_text(json.dumps({'start_epoch':budget['start_epoch'],'frozen_files':frozen},indent=2)+'\n')
    print('Authorized additional7200seconds,seed11 only. Baselines remain seen development material.',flush=True)
if __name__=='__main__':main()
