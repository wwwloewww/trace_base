"""Archive W2-b's fixed experiment, update handoff, and leave the phase stopped."""
import hashlib,json
from pathlib import Path
from finalize_webshop_w2 import table,pct,ci

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/webshop/stage2b_gap_aware_dorm';EV=ROOT/'evidence/webshop/stage2b'
GROUPS=('dormant-kv','dormant-lora','offline-sft-lora')
LABELS={'bare':'Bare（W1）','dormant-kv':'GapDormant KV','dormant-lora':'GapDormant LoRA','offline-sft-lora':'GapOffline SFT LoRA',
    'w2-dormant-kv':'W2 Dormant KV','w2-dormant-lora':'W2 Dormant LoRA','w2-offline-sft-lora':'W2 Offline SFT LoRA'}
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def main():
    assert not (EV/'completion.json').exists(),'Already finalized; numerical summaries can be recomputed separately'
    protected=json.loads((EV/'implementation-checks.json').read_text())['archived_inputs_sha256']
    for file,digest in protected.items():assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest
    progress=json.loads((EV/'eval-progress.json').read_text())
    assert progress['stages']=={'retrieved':39} and progress['episodes_retrieved']==300
    assert all(j['worker_exit']==0 for j in progress['jobs'])
    snapshots=[json.loads(p.read_text()) for p in sorted((EV/'platform-snapshots').glob('*.json'))]
    assert len(snapshots[-1]['tasks'])==42 and all(t['application_status']=='FINISHED' for t in snapshots[-1]['tasks'])
    peak=max(snapshots,key=lambda s:s['running_gpus'])
    actors=[json.loads(p.read_text()) for p in (RUN/'eval').glob('*/*/retrieved/output/smoke/rank-*/runtime.json')]
    assert len(actors)==300 and all('MI308X' in r['device'] for r in actors)
    receipts=[]
    for f in sorted(RUN.glob('*/*/*/retrieval.json')):
        r=json.loads(f.read_text());assert r['worker_exit']==0
        plan=json.loads((f.parent/'plan.json').read_text())
        receipts.append({'run':str(f.parent.relative_to(RUN)),'stage':plan['stage'],'gpus':plan['gpus'],
            'group':plan['group'],'archive_sha256':r['archive_sha256'],'worker_exit':0})
    write(EV/'execution-summary.json',{'training_jobs':3,'evaluation_jobs':39,'new_dev_episodes':300,
        'training_requested_gpus':24,'evaluation_requested_gpus':300,'observed_peak_running_gpus':peak['running_gpus'],
        'peak_snapshot_time_utc':peak['time_utc'],'all_remote_jobs_finished':True,'all_production_exits_zero':True,
        'all_actors_MI308X':True,'torch_versions':sorted({r['torch'] for r in actors}),
        'transformers_versions':sorted({r['transformers'] for r in actors}),
        'source_w2_commit':'f6dfcf6f297c4a2a4653fcd14dd4ae7f6ff5d266',
        'new_train_rollouts':0,'bare_and_W2_reruns':0,'bailian_calls':0,'test_sessions_opened':0,'archive_receipts':receipts})
    pools=json.loads((EV/'pool-summary.json').read_text());training=json.loads((EV/'training-summary.json').read_text())
    groups=json.loads((EV/'cohort-results.json').read_text())['groups'];pairs=json.loads((EV/'paired-summary.json').read_text())
    order=['bare','w2-dormant-kv','dormant-kv','w2-dormant-lora','dormant-lora','w2-offline-sft-lora','offline-sft-lora']
    results=table(['组别','严格成功 /100','成功率95%CI（%）','平均score','平均score 95%CI','购买局数','下单精准率'],[
        [LABELS[g],groups[g]['successes'],ci(groups[g]['strict_success_ci95'],100),f"{groups[g]['mean_score']:.6f}",
            ci(groups[g]['mean_score_ci95']),groups[g]['buy_episodes'],pct(groups[g]['purchase_precision']) if groups[g]['purchase_precision'] is not None else '—'] for g in order])
    paired_table=table(['A − B','胜/负','成功差 pp [95%CI]','McNemar p / Holm8','均分差 [95%CI]','置换 p / Holm8'],[
        [LABELS[r['a']]+' − '+LABELS[r['b']],f"{r['paired_wins']}/{r['paired_losses']}",
            f"{r['success_difference']*100:+.2f} {ci(r['success_difference_ci95'],100)}",
            f"{r['mcnemar_exact_two_sided_p']:.5g} / {r['mcnemar_holm8_p']:.5g}",
            f"{r['mean_score_difference']:+.5f} {ci(r['mean_score_difference_ci95'])}",
            f"{r['paired_permutation_two_sided_p']:.5g} / {r['permutation_holm8_p']:.5g}"] for r in pairs['comparisons']])
    behavior=table(['组别','格式/合法率','购买局数（占比）','下单精准率','search占比','导航占比','未购买耗尽15步','重复查询局'],[
        [LABELS[g],f"{pct(groups[g]['format_compliance'])}/{pct(groups[g]['legal_action_rate'])}",
            f"{groups[g]['buy_episodes']}（{pct(groups[g]['buy_episode_share'])}）",
            pct(groups[g]['purchase_precision']) if groups[g]['purchase_precision'] is not None else '—',
            pct(groups[g]['action_shares']['search']),pct(groups[g]['action_shares']['click[Back/Next/Prev]']),
            groups[g]['exhausted_without_purchase_episodes'],groups[g]['repeated_identical_query_episodes']] for g in order])
    categories=('search','click[product]','click[option]','click[Buy Now]','click[details]','click[Back/Next/Prev]')
    actions=table(['组别',*categories],[[LABELS[g],*[f"{groups[g]['action_types'].get(k,0)}（{pct(groups[g]['action_shares'][k])}）" for k in categories]] for g in order])
    pool_table=table(['动作类别','既有候选','wake','新dorm','合并376条'],[
        [k,pools['candidate_action_types'][k],pools['wake_action_types'].get(k,0),n,pools['combined_action_types'][k]]
        for k,n in pools['selected_action_types'].items()])
    train_table=table(['组别','在线合法率','末四步wake/dorm loss','裁剪前梯度峰值','空生成','参考门槛'],[
        [LABELS[g],pct(r['online_legal_action_rate']) if r['online_legal_action_rate'] is not None else '—',
            f"{r['last_four_wake_loss']:.5f}/{r['last_four_dorm_loss']:.5f}",f"{r['preclip_gradient_peak']:.5f}",
            r['visible_empty_generations'] if r['visible_empty_generations'] is not None else '—',
            '不适用（CE）' if r['reference_gate_passed'] is None else ('通过' if r['reference_gate_passed'] else '仅记录，未通过')]
        for g,r in training['groups'].items()])
    findings=[]
    for g in GROUPS:
        r=groups[g];old=groups['w2-'+g];h=pairs['hypothesis'][g]
        findings.append(f"{LABELS[g]}：成功{r['successes']}/100、均分{r['mean_score']:.6f}，购买{r['buy_episodes']}局（W2为{old['buy_episodes']}），精准率{pct(r['purchase_precision']) if r['purchase_precision'] is not None else '无购买'}。"
            +('严格成功与均分均超过Bare及对应W2。' if h['strict_and_mean_point_improvements_vs_bare_and_matched_W2'] else '未达到严格成功与均分同时超过Bare及对应W2的全部点估计目标。')
            +('两项指标对两类对照均通过Holm8显著性要求。' if h['both_metrics_significant_vs_both_comparators_holm8'] else '未达到两项指标对两类对照均显著的完整要求。'))
    report='# WebShop W2-b：Gap-Aware 定向休眠锚定\n\n三组47步训练、固定Step47的300条dev评测与统计已完成，当前暂停。零新增train采集；Bare与W2旧结果直接复用。两个封存测试集均未触碰，不启动下一阶段。\n\n## 主要结果\n\n'+'\n\n'.join(findings)+'\n\n'+results+'\n\n'
    report+='## 唯一实验因素与冻结数据\n\n从W1/W1-ext原1400题的成功分支，按原入池条件恢复1550条无反思合法正常延续步：跳过子分支第0步，排除与wake同状态，按(task_id,prefix_sha256)去重。候选六类计数与原归档一致。沿用W1-ext的排序、seed17分层shuffle及轮转pop，仅替换各类配额；旧188条dorm中保留126条，新增的62条全部用于补足Buy Now。\n\n'+pool_table+'\n\n合并训练中Buy Now恰为94/376=25%。所有dorm的teacher_prompt==student_prompt，同wake状态、dev/test任务交集均为0。\n\n'
    report+=f"wake SHA-256：`{pools['wake_sha256']}`；新dorm SHA-256：`{pools['dorm_gap_aware_sha256']}`。新池上传项目OSS并完整回读校验。W1/W1-ext/W2原文件未修改。\n\n"
    report+='## 完全匹配的训练与推理\n\n复用W2实际部署包，仅在独立副本替换dorm.jsonl及其固定校验摘要。训练主循环、采样、解码、损失和梯度代码不变；从同一冻结Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`重新初始化，不继承W2训练权重。原生环境与依赖包、32槽中性chat零FP32残差、LoRA r16/alpha32均不变。KV为2,359,296参数、lr=2e-3；LoRA为43,646,976参数、lr=1e-4。\n\n三组各8卡、每步4 wake+4 dorm，47步，warmup4、余弦衰减至0.1、裁剪1、seed17/stride8；均保存24和47步。在线组固定冻结裸教师、EMA0、no-think、skip_tokens0、全序列Forward KL，训练采样temp1/top_p1/top_k0/1024上限；离线组采用与W2相同completion CE及EOS，按样本completion均值再对8样本平均，即0.5 wake+0.5 dorm。旧池单步反思来源不变，因此离线组仍为同池SFT+Rehearsal对照。\n\n'+train_table+'\n\n188次wake行号、顺序、种子、task_id均逐条匹配各自W2，dorm抽样行号与种子也匹配。所有组有限、无持续空生成崩塌，全部按预设Step47放行，未用dev挑选检查点。参考合法率90%与末四步wake/dorm KL 0.25/0.15仅记录。\n\n'
    report+='## 八项预设配对统计\n\n同一100题dev（SHA `62d98a407670d4b41746c3d0e0d0a29f1f2f4f555e27330a9efcbe5733aeac63`），MI308X、no-think贪婪、96输出token、15步。仅新增三组各100题，Bare及W2旧组零重跑。任务级配对Bootstrap20000次、seed17，严格成功用双侧精确McNemar；均分采用配对差值CI与双侧置换检验。非零差值<=18时精确枚举，否则200000次sign-flip及+1修正。成功和均分分别按同一8项比较做Holm校正，保留原始p。\n\n'+paired_table+'\n\n'
    report+='## 行为与下单精准率\n\n下单精准率=严格成功局数/至少一次合法Buy Now的局数；无购买时记为未定义。动作占比以全部执行步为分母，非法/未解析步另计。\n\n'+behavior+'\n\n'+actions+'\n\n'
    report+=f"## 执行、隔离与结果边界\n\n三组训练共24卡；评测39个合法1/2/4/8卡作业，共申请300卡。平台快照观测同时RUNNING峰值为{peak['running_gpus']}卡；不将申请量混同实测并发。全部42个生产作业FINISHED、退出0，300个actor均核验MI308X及原生train前缀重放，日志/归档由OSS CLI回收，固定Step47权重上传后完整回读。教师、学生均本地执行，零百炼API调用。\n\nW2-b配额依据W2开发结果提出，本轮是开发集上的单因子迭代验证，不等同于独立测试证据。精准率与购买覆盖率须联合解释；仅严格成功提高不足以证明均分目标达成。W2的既有比较仅复用，不并入本轮Holm8检验族。\n\n"
    report+='[训练验收](../evidence/webshop/stage2b/training-summary.json) · [逐条匹配W2](../evidence/webshop/stage2b/matched-w2-draws.json) · [七组结果](../evidence/webshop/stage2b/cohort-results.json) · [配对统计](../evidence/webshop/stage2b/paired-summary.json) · [逐题数值得分](../evidence/webshop/stage2b/dev-task-scores.json) · [执行归档](../evidence/webshop/stage2b/execution-summary.json)。\n\nW2-b完成后暂停，不新增采集、训练或评测；WebShop test与Retail独立测试继续封存，ALFWorld仍正式封口，Retail保持暂停。\n'
    (ROOT/'reports/webshop_stage2b_results.md').write_text(report)
    p=ROOT/'README.md';old=p.read_text();old=old.replace('## 最新结果：WebShop W2 完成并暂停','## 已归档：WebShop W2 完成并暂停',1)
    head,rest=old.split('\n\n',1)
    summary='## 最新结果：WebShop W2-b 完成并暂停（2026-12-06）\n\n'+'\n\n'.join(findings)+'\n\n'+results+'\n\n'
    summary+='零新增采集，只替换188条dorm配比；固定Step47完成300条dev，Bare/W2零重跑。完整8项配对统计与行为分析见[报告](reports/webshop_stage2b_results.md)和[接手文档](docs/HANDOFF.md)。测试继续封存，不启动下一阶段。\n\n'
    p.write_text(head+'\n\n'+summary+rest)
    p=ROOT/'docs/HANDOFF.md';old=p.read_text();old=old[old.index('\n\n')+2:]
    head='> 当前状态（2026-12-06）：WebShop W2-b已完成，三组47步训练及300条dev配对评测归档，当前暂停；测试不开放，不自动启动下一阶段。\n\n'
    section='## WebShop W2-b 接手入口\n\n'+'\n\n'.join(findings)+'\n\n'+results+'\n\n'
    section+='运行根为`runs/webshop/stage2b_gap_aware_dorm/`，摘要在`evidence/webshop/stage2b/`。新dorm188条中Buy Now94，其余28/22/20/14/10；从现成1550候选选择，零采集。wake及所有训练配方不变，逐条匹配W2实际draws。\n\n实际生产训练为各组`train/<group>/w00`；300条dev为各组`eval/s00-a00`至`s12-a00`。全部42作业结束，未重跑Bare或W2。数据/打包入口为`build_webshop_stage2b_pool.py`和`scripts/nebula/prepare_webshop_stage2b.py`；数值复算为`scripts/summarize_webshop_stage2b.py --stage train/dev`。部署代码仅在独立副本替换dorm固定校验摘要，其余训练/解码逻辑与W2字节一致。\n\n[正式报告](../reports/webshop_stage2b_results.md) · [配对结果](../evidence/webshop/stage2b/paired-summary.json) · [逐题数值](../evidence/webshop/stage2b/dev-task-scores.json)。只复算已有归档，不自动重交任务、采集新数据或解封测试。以下W2/W1内容为历史阶段。\n\n'
    pos=old.index('## WebShop W2 完成结果');p.write_text(head+old[:pos]+section+old[pos:])
    write(EV/'completion.json',{'completed':True,'training_groups':3,'new_dev_episodes':300,'new_train_rollouts':0,
        'bare_and_W2_reruns':0,'webshop_test_sessions':0,'retail_independent_test_read':False,'next_stage_started':False,
        'post_stage_state':'paused'})

if __name__=='__main__':main()
