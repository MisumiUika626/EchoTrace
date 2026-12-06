"""Summarize the fixed single-seed, post-unseal extension after completion."""
import json,hashlib
from pathlib import Path
R=Path('docs/verification/short-corpus/2026-12-03-lora-pilot')
def read(n):return json.loads((R/n).read_text())
def main():
    d=read('seed-decision.json');assert d['status']=='formal_complete' and d['completed_seeds']==[11]
    m=read('metrics.json');q=m['probe64']['Q1-seed11']['internal8'];c=m['probe64']['C1']['internal8'];a=m['comparisons']['Q1-seed11-vs-C1'];b=m['comparisons']['Q1-seed11-vs-Q0'];t=read('Q1-seed11-training.json');r=read('Q1-seed11-resources.json');budget=read('runtime-budget.json')
    rules={'net_at_least4':a['net']>=4,'clear_request_not_worse':len(q['request_social_misaccept_ids'])<=len(c['request_social_misaccept_ids']),'ordinary_loses_at_most1':q['groups']['ordinary_social']>=c['groups']['ordinary_social']-1,'fixed_at_least2families':a['fixed_families']>=2}
    decision={'rules':rules,'all_rules_pass':all(rules.values()),'recommendation':'worth_rerunning_only' if all(rules.values()) else 'retain_C_no_expansion','single_seed_only':True,'evaluation_status':'post_unseal_seen_development_probes','human_naturalness':'pending','fixed_vs_C1':len(a['fixed_ids']),'new_errors_vs_C1':len(a['new_error_ids']),'net_vs_C1':a['net'],'fixed_family_n':a['fixed_families'],'net_vs_Q0':b['net']}
    (R/'extension-decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2)+'\n')
    artifacts={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (R/'adapter-seed11').iterdir() if p.is_file()}
    (R/'adapter-manifest.json').write_text(json.dumps({'seed':11,'epoch':3,'training_records':146,'updates':57,'upstream_model':read('upstream-model.json'),'files':artifacts,'train_data_sha256':read('data-manifest.json')['files']['train.json'],'frozen_base_unchanged':t['frozen_before']==t['frozen_after'],'human_review':'pending'},ensure_ascii=False,indent=2)+'\n')
    budget['model_runtime_end_epoch']=d['finished_epoch'];budget['elapsed_seconds']=d.get('active_attempt_seconds',d['finished_epoch']-budget['start_epoch']);budget['charged_total_seconds']=budget.get('prior_charged_seconds',0)+budget['elapsed_seconds'];budget['status']='formal_seed11_complete';(R/'runtime-budget.json').write_text(json.dumps(budget,indent=2)+'\n')
    lines=['# Qwen3-0.6B LoRA追加单种子结果 · 2026-12-04','',f"**Q1相对C1纠正{len(a['fixed_ids'])}条、新增{len(a['new_error_ids'])}条错误，净增{a['net']}条；纠正覆盖{a['fixed_families']}个家族。** 本轮仅种子11，64条已在追加授权前解封，属于固定方案开发对照，不能称独立未见验证。",'', '人工自然度未确认，可直接发送增量未知。完整草稿及匿名复核见human-review.md；原60分钟阶段报告见extensions/2026-12-04-seed11/before-report.md。','', '## 质量对照','', '|指标|C1|Q0|Q1种子11|','|---|---:|---:|---:|']
    for label,key in [('64条内部允许集合命中','allowed_hits'),('内部固定8类单值宏F1','macro_f1'),('多条家族全组命中','multi_case_all_correct_family_n')]:
        vals=[m['probe64'][n]['internal8'][key] for n in ('C1','Q0','Q1-seed11')];lines.append('|'+label+'|'+'|'.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in vals)+'|')
    for label,get in [('普通社交16条正确',lambda x:x['groups']['ordinary_social']),('明确请求社交误接/21',lambda x:len(x['request_social_misaccept_ids'])),('解析失败/64',lambda x:len(x['parse_failure_ids']))]:lines.append('|'+label+'|'+'|'.join(str(get(m['probe64'][n]['internal8'])) for n in ('C1','Q0','Q1-seed11'))+'|')
    lines+=['','内部类0和6无单值支持，固定8类宏F1含零支持类；主指标为允许集合命中。Q0全部输出“0其他轻量”，严格解析失败；0次社交误接不能解释为理解或安全更好。','', '|探针组|C1|Q0|Q1|','|---|---:|---:|---:|']
    for group in q['groups']:lines.append('|'+group+'|'+'|'.join(str(m['probe64'][n]['internal8']['groups'][group]) for n in ('C1','Q0','Q1-seed11'))+'|')
    lines+=['','旧54条仅开发回归：'+ '；'.join(n+f" {m['old54_external5'][n]['allowed_hits']}/54" for n in ('C1','Q0','Q1-seed11'))+'。C0历史42/54，不重跑或覆盖。C0到C1同时包含格式和标签修订，不能作单因素归因。','', '## 固定继续门槛','']
    lines += ['- '+k+'：'+('满足' if v else '未满足') for k,v in rules.items()]
    lines += ['', '建议：'+('只支持值得用新家族复跑，不宣称稳定收益。' if all(rules.values()) else '保留C作为开发基线，本轮不扩大训练；按已保存错误归因决定下一笔投入。'),'', '## 训练与资源','',f"原始底座重新加载，全新适配器；固定146条、3轮、57更新，r8/alpha16/dropout.05、AdamW1e-4、有效batch8，与原计划一致。训练耗时{t['training_seconds']/60:.2f}分钟，本次模型进程至评测结束{budget['elapsed_seconds']/60:.2f}分钟，连同保守计入的中断尝试共{budget['charged_total_seconds']/60:.2f}分钟（累计预算120分钟，不含会话中断等待）。峰值Q1进程RSS{t['peak_rss_mib']:.2f}MiB；不代表全系统峰值。",'',f"冻结底座前后SHA256一致：{t['frozen_before']==t['frozen_after']}；适配器非零梯度：{t['adapter_gradient_nonzero']}；更新参数张量{t['adapter_parameters_changed']}个。适配器与哈希见adapter-seed11/及adapter-manifest.json。",'',f"Q1预热generate中位数/95分位{r['p50_ms']:.1f}/{r['p95_ms']:.1f}ms；C1含embedding的相应值见metrics.json。generate不含本地分词/渲染；端到端表是分阶段组合估计，不能冒充真实正式入口测时。三组按实际草稿/待处理分别报告，避免把多拒绝当速度收益。",'', '## 草稿和审核边界','']
    for n in ('C1','Q0','Q1-seed11'):
        v=m['drafts'][n];lines.append(f"- {n}：草稿{v['probe64_draft_n']}条、待处理{v['probe64_pending_n']}条；其中{v['probe64_drafts_from_wrong_class_n']}条草稿来自不允许的分类，全部自然度待人工。")
    lines += ['',f"匿名复核共{m['review']['review_case_n']}个案例、{m['review']['variant_n']}个去重变体。64条因Q0均无效而全有分类分歧，固定8条一致样本没有可选项，实际0条，未伪造一致记录。",'', '没有自动发送、拼接、执行、代提交或正式入口接入。权限设置仍仅允许资料分析，不能从历史答应或模型输出扩大授权。没有用AI预标注替代人工，也没有读取自有封存最终测试集做推理或评分。','', '## 可追溯性与局限','', '两次环境中断各留下5个更新且无完整适配器，日志已完整保留。用户随后明确改为累计实际模型运行时间，先前更新、初始化及未完成步按保守值计入；后续采用每步断点及单调时钟，不把中断等待计入。恢复时保持优化器、随机状态和数据顺序，不按质量挑选尝试。原资源停止及解封时间快照完整保留；追加授权明确发生在解封后，未重新命名为预测前冻结的新盲测。追加前后训练/输入/提示词指纹一致，未按探针失败更改参数。原继续门槛沿用，但单种子且已见开发探针不支持最终泛化结论。所有修改过/看过的探针继续归开发。','', '独立复核3项Important已用失败测试复现修复：旧分组计数、候选条件损失归因、共同硬超时。条件前后候选数分列，不能把错功能或无效输出算成检索失败。完整测试证据与2项既有失败见verification.md。','']
    (R/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(decision,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
