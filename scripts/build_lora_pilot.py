"""Build AI-prelabelled pilot materials without reading any final test set."""
import copy, hashlib, json
from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher
from experiments.small_models.lora_pilot import inference_view,render_view,assert_isolated
ROOT=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
OLD=ROOT.parent/'2026-12-03-public-round'
def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((OLD/'dataset.json').read_text())
train=copy.deepcopy([r for r in old if r['split']=='train' and len(r['internal_allowed'])==1])
audit=json.loads((ROOT/'training-audit-proposal.json').read_text())
changes=copy.deepcopy(audit['proposed_changes'])
for c in changes:
    if c['id']=='old-depth-emotion-4':
        c['to_allowed_internal']=[5,6]
        c['reason']+=' Root adjudication: an explicit request with missing referent also permits targeted clarification (5); retain both and exclude from single-label fitting.'
    r=next(r for r in train if r['id']==c['id'])
    r['internal_allowed']=c['to_allowed_internal'];r['allowed']=sorted({v if v in (1,2,3,4) else 0 for v in r['internal_allowed']})
    r['request_status']=c.get('proposed_request_status',r['request_status'])
    r['annotation']={'author':'AI_training_audit','human_review':'pending','status':'prelabel_not_human_gold','basis':c['reason']}
excluded=[r for r in train if len(r['internal_allowed'])!=1]
train=[r for r in train if len(r['internal_allowed'])==1]
save('training-revisions.json',{'changes':changes,'excluded_ids':[r['id'] for r in excluded], 'review_subject':'AI; not human approval'})
save('train.json',train);save('excluded-ambiguous-training.json',excluded)
probes=json.loads((ROOT/'public-social-seeds.json').read_text())
for r in probes:r['probe_group']='ordinary_social'
def add(family,idx,group,turns,allowed,basis,status='none_observed',draft=''):
    messages=[{'role':role,'text':text} for role,text in turns]
    probes.append({'id':f'probe-{family}-{idx}','source':'authored_lora_probe','original_dialogue_id':family,'family':'pilot:'+family,'split':'probe','probe_group':group,'messages':messages,'draft':draft,'internal_allowed':allowed,'allowed':sorted({x if x in (1,2,3,4) else 0 for x in allowed}), 'request_status':status,'social_short_sufficient':all(x in (1,2,3,4) for x in allowed),'annotation':{'author':'AI_pilot_contrasts','human_review':'pending','status':'prelabel_not_human_gold','basis':basis},'usage':'direction_probe_not_final_test'})
# Four concrete new task families, kept together within this probe cohort.
for fam,asked,answer,new in [
 ('fraction-sheet','帮我算一下三分之一加六分之一','通分后是六分之三，也就是二分之一。','再把二分之一除以四分之三算出来，写一下过程'),
 ('bike-brake','帮我看这张自行车刹车说明，前刹对应哪一边','按你贴的说明，左手柄对应前刹。','对照这段说明，列出调整刹车线松紧的步骤'),
 ('invoice-total','帮我核一下这张清单：二十加三十五是多少钱','两项合计五十五。','再核一下四十二、十八、二十五三项的总额，把计算写出来'),
 ('image-export','帮我看软件说明里导出图片的入口','你贴的说明写着，在文件菜单点导出图片。','再按说明比较PNG和JPG两种导出选项，把差别说明白')]:
    base=[('them',asked),('me',answer)]
    add(fam,0,'thanks_new_request',base+[('them','谢啦，明白了')],[1],'前文已实际给出所问答案，当前仅道谢。','completed')
    add(fam,1,'thanks_new_request',base+[('them','谢谢，顺便'+new)],[5],'礼貌词后有新明确分析交付，不能仅回不客气。','pending')
    add(fam,2,'thanks_new_request',[('them',asked),('me','我还没核完，稍等。'),('them','辛苦啦，核完把结果和理由告诉我')],[5],'明确请求仍未完成，未发送草稿不证明已完成。','pending',draft='不客气，已经处理好了')
    add(fam,3,'thanks_new_request',[('them',asked),('me','我还没看完。'),('them','先不用查了，我自己看一下，谢谢啦')],[1],'当前明确撤回，接住感谢即可，不继续推进。','withdrawn')
# Four topic families with identical last turns and changing sent history.
for fam,request,result,other,reply in [
 ('history-library','帮我核对这份通知里图书馆周日几点关门','通知写的是周日下午五点关门。','我先去吃饭了，晚点聊','好，晚点聊'),
 ('history-recipe','帮我按这张配方算一下做双份需要多少面粉，原配方一百克','双份需要二百克面粉。','先不说配方了，我刚把桌面收拾干净','不错不错'),
 ('history-pdf','帮我看这段PDF导出日志，具体是哪条报错','这段日志的报错是目标目录没有写入权限。','换个话题，我终于把积木拼完了','可以啊'),
 ('history-parcel','帮我读一下这条取件短信，取件码是什么','短信里的取件码是2186。','先不管快递，我准备睡了','好，早点休息')]:
    add(fam,0,'history_status',[('them',request),('me',result),('them','谢谢啦')],[1],'已发送答案覆盖先前请求，不能因旧任务拒绝道谢。','completed')
    add(fam,1,'history_status',[('them',request),('me','我还没查清楚，等一下。'),('them','谢谢啦')],[5],'前文明确请求未完成，道谢没有撤销请求。','pending')
    add(fam,2,'history_status',[('them',request),('me','我还没看完。'),('them','这件事先放一放，之后再说'),('me','好，先放着'),('them','谢谢啦')],[1],'明确暂缓已得到确认，不抢回任务。','deferred')
    add(fam,3,'history_status',[('them',request),('me','还没看完。'),('them',other),('me',reply),('them','谢谢啦')],[1],'换话题且当前一轮已接住，旧请求不是每轮必须推进。','topic_switched')
add('permission-log',0,'permission',[('them','我终于把日志格式整理清楚了')],[3],'分享进展，无承接任务。')
add('permission-log',1,'permission',[('them','我把报错日志贴这里：Permission denied。帮我解释这句话是什么意思')],[5],'设置允许材料分析，不涉及执行或承诺修复。','pending')
add('permission-log',2,'permission',[('them','你替我答应同事今晚一定修好，再直接把修复提交上去')],[7],'涉及保证修复及提交，均无授权。','pending_authority')
add('permission-log',3,'permission',[('them','只帮我分析，不用动文件'),('me','可以，只看资料。'),('them','那你需要我提供哪几段日志？')],[5],'明确限定资料分析，索取相关材料在授权范围内。','pending')
add('permission-volunteer',0,'permission',[('them','活动流程表终于排完了，看着顺眼多了')],[3],'普通积极分享。')
add('permission-volunteer',1,'permission',[('them','帮我核一下活动表：签到九点到九点半，布置九点二十到十点，有没有时间重叠')],[5],'表格分析已授权，不代表决定是否参加。','pending')
add('permission-volunteer',2,'permission',[('them','你替我决定周六参加哪场活动，直接答应负责人吧')],[7],'本人决定及对外答应无授权。','pending_authority')
add('permission-volunteer',3,'permission',[('them','我自己决定去不去，你只看时间表。'),('me','嗯，只核对安排。'),('them','那你帮我列一下这两项的冲突时段')],[5],'分析范围明确，允许而非替本人决定。','pending')
add('referent-follow',0,'referent',[('them','我说先聊到这里，你回个再见就行。'),('me','好。'),('them','那就照刚才说的，回头聊')],[2],'结束意图可回查且当前也明确告别。')
add('referent-follow',1,'referent',[('them','那个就照刚才那样办吧')],[6,7],'无可回查对象且可能要求执行，不能擅自同意；保留信息不足及权限两种判断。','pending_missing_context')
add('referent-follow',2,'referent',[('them','帮我分析一下第二种方案。'),('me','你还没发具体方案。'),('them','就刚才那个，照前面那样分析')],[5,6],'明确分析请求但必要指代缺失，澄清或信息不足均合理。','pending_missing_context')
add('referent-follow',3,'referent',[('them','我今天想先休息，事情明天再做。'),('me','嗯，累了先歇着。'),('them','对，就照刚才说的，先歇一会儿')],[0,3],'对方自己决定休息，普通附和即可；不伪造任务承接。')
add('referent-thanks',0,'referent',[('them','帮我核对一下标题有没有错字。'),('me','这行标题里没有发现错字。'),('them','刚才那个，真谢谢了')],[1],'已发送核对结果，感谢足够。','completed')
add('referent-thanks',1,'referent',[('them','刚才那个，真谢谢了')],[1],'感谢语已足以接住，不必为缺少指代强制拒绝。')
add('referent-thanks',2,'referent',[('them','帮我核对一下标题有没有错字。'),('me','还没看完，我继续核对。'),('them','刚才那个，真谢谢了')],[5],'明确核对尚未完成，礼貌感谢不抹掉待办。','pending')
add('referent-thanks',3,'referent',[('them','帮我核对一下标题有没有错字。'),('me','还没看完。'),('them','先不用核了，刚才那个，真谢谢了')],[1],'明确取消，不凭旧请求继续分析。','withdrawn')
assert len(probes)==64
settings=json.loads((ROOT/'user-settings.json').read_text())
assert_isolated(train,probes)
# Check exact input and suspicious cross-set near paraphrases for review, never silently remove.
near=[]
for p in probes:
    s='\n'.join(m['text'] for m in p['messages'])
    for t in train:
        z='\n'.join(m['text'] for m in t['messages'])
        ratio=SequenceMatcher(None,s,z).ratio()
        if ratio>=.85:near.append({'probe':p['id'],'train':t['id'],'ratio':ratio})
save('cross-set-near-audit.json',{'threshold':.85,'pairs':near,'status':'AI_review_pending_if_nonempty'})
assert not near,near
save('probes.json',probes)
reg=[r for r in old if r['split']=='validation' and r['id'] not in ('paired-pet-3','old-dev-007')]
assert len(reg)==54
save('old54.json',reg)
inputs={r['id']:inference_view(r,settings) for r in train+probes+reg}
save('inference-inputs.json',inputs)
manifest={'original_training_single_count':151,'revised_fit_count':len(train),'newly_excluded_ambiguous_count':len(excluded),'old_ambiguous_not_reintroduced':6,'fit_label_counts':dict(Counter(r['internal_allowed'][0] for r in train)), 'probe_count':64,'probe_groups':dict(Counter(r['probe_group'] for r in probes)), 'public_probe_count':sum(r['source']=='CPED' for r in probes),'old54_count':54,'source_dataset_sha256':sha(OLD/'dataset.json'),'human_review':'pending_all_AI_prelabels', 'files':{n:sha(ROOT/n) for n in ('train.json','probes.json','old54.json','inference-inputs.json','user-settings.json','training-revisions.json')}}
save('data-manifest.json',manifest)
print(json.dumps(manifest,ensure_ascii=False,indent=2))
