"""Report complete DF dev only. Never release R2/M2 or test automatically."""
import argparse,hashlib,json,math,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'runs/modern_benchmarks'
ORDER=('Bare','DF-Unanchored KV','DF-Dormant KV M1','DF-Dormant LoRA')
CATS=('Base','Long-Context','Missing Functions','Missing Parameters')


def paired(bare,other):
    if set(bare)!=set(other)or len(bare)!=120:raise ValueError('Need identical 120 dev identities')
    wins=sum(other[k]and not bare[k]for k in bare);losses=sum(bare[k]and not other[k]for k in bare);n=wins+losses
    p=min(1.,2*sum(math.comb(n,k)for k in range(min(wins,losses)+1))/2**n)if n else 1.
    import numpy as np
    delta=np.array([int(other[k])-int(bare[k])for k in sorted(bare)],dtype=np.float64)
    rng=np.random.default_rng(17);draws=rng.integers(0,len(delta),size=(20000,len(delta)))
    ci=(100*np.quantile(delta[draws].mean(axis=1),[.025,.975])).tolist()
    return {'wins':wins,'losses':losses,'ties':120-n,'exact_mcnemar_p':p,'difference_pp':100*(wins-losses)/120,
        'paired_task_bootstrap_95_CI_pp':ci,'bootstrap_seed':17,'bootstrap_draws':20000,'independent_task_clusters':120}


def outcomes(group,artifact,prefix):
    group_id=hashlib.sha256((group+':'+artifact['sha256']).encode()).hexdigest();rows={}
    for shard in range(8):
        pointer=json.loads((LOCAL/f'{prefix}-dev-{group_id[:16]}-s{shard}-job.json').read_text())
        plan=Path(pointer['plan']);receipt=json.loads((plan.parent/'retrieval.json').read_text())
        if receipt['exit_code']!=0 or receipt.get('full_oss_readback_verified')is not True:raise ValueError('Unverified dev receipt')
        part=json.loads((plan.parent/'retrieved/output/eval-complete.json').read_text())
        if part['group']!=group or part['artifact_sha256']!=artifact['sha256']or part['role']!='dev':raise ValueError('Mismatching final group')
        for r in part['rows']:
            if r['task_id']in rows:raise ValueError('Duplicate dev id')
            rows[r['task_id']]=r['success']
    if len(rows)!=120:raise ValueError('Incomplete dev set')
    return rows


def report():
    metrics=json.loads((ROOT/'evidence/bfcl_v4_mt/df-v1-dev-metrics.json').read_text())
    execution=json.loads((ROOT/'evidence/bfcl_v4_mt/df-v1-progress.json').read_text())
    if (metrics['status']!='complete_report_and_pause_required'or metrics['tasks_verified']!=360
        or execution['status']!='dev_complete_report_and_pause_required'or execution['dev_tasks_verified']!=360
        or execution['final_manifest_sha256']!=metrics['final_manifest_sha256']or metrics['test_tasks_read']!=0):
        raise PermissionError('Need three fully verified dev groups and complete diagnostics')
    original=json.loads((ROOT/'evidence/bfcl_v4_mt/thinking-dev-metrics.json').read_text())
    old_final=json.loads((ROOT/'evidence/bfcl_v4_mt/thinking-final-groups.json').read_text())['final']['registry']
    final=json.loads((ROOT/'evidence/bfcl_v4_mt/df-v1-final-groups.json').read_text())['final']['registry']
    if metrics['split_sha256']!=original['split_sha256']:raise ValueError('DF/Bare dev cohort differs')
    bare=outcomes('Bare',old_final['groups']['Bare'],'bfcl-main4');comparisons={}
    for group in ORDER[1:]:comparisons[group]=paired(bare,outcomes(group,final['groups'][group],'bfcl-df-v1'))
    groups={'Bare':original['groups']['Bare'],**metrics['groups']}
    for group in ORDER:
        if not groups[group]['complete']or groups[group]['overall']['tasks']!=120:raise ValueError('Incomplete group')
    rate=lambda x:'—'if x is None else f'{100*x:.2f}%'
    lines=['# BFCL-V4 Decision-Focused Wake KL 单次诊断','',
        '**三组各120题dev已完成；本轮到此停止，不自动启动R2、M²或test-200。八张H20保留待命。**','',
        '固定Qwen3-14B Thinking、冻结91W+91D池、2 epochs/46 updates、原120题dev及H20同型评测。'
        'Wake中闭合边界及之前权重0.05、边界之后动作和EOS权重1，未闭合全部0.05，按原token数平均；dorm全token权重1。'
        'KV学习率5e-4、LoRA5e-5，warmup4、cosine floor0.1、clip1、seed17。'
        '与旧配方相比同时调整了学习率，不能把旧/新差异单独归因于KL分权。Bare复用冻结H20成绩，不新增采样。','',
        'M¹ 单卡训练遇到显存不足后，从初始权重在四张H20重跑46步。四卡按原逻辑批次归约梯度，每步只做一次优化器更新。'
        '四份末态权重SHA-256一致，正式dev只使用该末态。另两组按单卡完成既定训练。','',
        '| 组别 | 总体 /120 | Base /30 | Long-Context /30 | Missing Functions /30 | Missing Parameters /30 |',
        '|---|---:|---:|---:|---:|---:|']
    for group in ORDER:
        g=groups[group];lines.append('| '+group+' | '+str(g['overall']['successes'])+'/120 | '+' | '.join(str(g['categories'][c]['successes'])+'/30'for c in CATS)+' |')
    lines+=['','| 组别 | 工具语法合法率 | 执行器接受率 | 思考未闭合 /生成 | 截断 /生成 | 平均token /生成 |','|---|---:|---:|---:|---:|---:|']
    for group in ORDER:
        g=groups[group]['overall'];lines.append('| '+group+' | '+' | '.join(rate(g[k])for k in ('tool_syntax_valid_rate','executor_acceptance_rate','unclosed_thinking_generation_rate','truncated_generation_rate'))+f" | {g['mean_generated_tokens_per_generation']:.1f} |")
    lines+=['','| 与Bare配对 | 净增题数 | 胜 /负 /平 | 精确McNemar p | 差值95% CI（pp） |','|---|---:|---:|---:|---:|']
    for group,c in comparisons.items():lines.append(f"| {group} | {c['wins']-c['losses']:+d} | {c['wins']} /{c['losses']} /{c['ties']} | {c['exact_mcnemar_p']:.6g} | [{c['paired_task_bootstrap_95_CI_pp'][0]:.2f}, {c['paired_task_bootstrap_95_CI_pp'][1]:.2f}] |")
    m1=groups['DF-Dormant KV M1']['overall'];above=m1['successes']>27;closed=m1['unclosed_thinking_generation_rate']<=.045
    m1_pair=comparisons['DF-Dormant KV M1']
    clearly_above=above and m1_pair['exact_mcnemar_p']<.05 and m1_pair['paired_task_bootstrap_95_CI_pp'][0]>0
    if not clearly_above:
        decision_name='stop_BFCL_further_tuning'
        conclusion='配对结果未显示明确提升，按本轮止损规则结束 BFCL 调优。'
    elif not closed:
        decision_name='stop_at_dev_think_closure_gate'
        conclusion='配对结果显示明确提升，思考未闭合率超过 4.5%，本轮止于 dev。'
    else:
        decision_name='report_pass_and_wait_for_user'
        conclusion='配对提升与思考未闭合率均达到门槛，等待用户决定是否启动下一阶段。'
    decision={'M1_successes':m1['successes'],'bare_successes':27,'above_bare_point_estimate':above,
        'clear_improvement':clearly_above,'unclosed_within_4p5_percent':closed,'paired_vs_bare':m1_pair,
        'test_released':False,'R2_or_M2_started':False,'decision':decision_name}
    old_unanchored=original['groups']['Unanchored KV']['overall']
    new_unanchored=groups['DF-Unanchored KV']['overall']
    lines+=['','95% CI为按120个独立task_id配对重采样的20,000次Bootstrap（seed17）；本次每个任务只有一个固定种子，故与任务级配对Bootstrap等价。M¹ vs Bare为主比较，其余为固定参照，不依据dev选择载体或检查点；p值未作多重比较校正。','',
        '未锚定 KV 的思考未闭合率从旧配方的 '
        f"{rate(old_unanchored['unclosed_thinking_generation_rate'])} 降到 {rate(new_unanchored['unclosed_thinking_generation_rate'])}，"
        f"平均生成长度从 {old_unanchored['mean_generated_tokens_per_generation']:.1f} 降到 "
        f"{new_unanchored['mean_generated_tokens_per_generation']:.1f} token，成功数从 "
        f"{old_unanchored['successes']}/120 变为 {new_unanchored['successes']}/120。",'',
        '## 预设停点','',
        '将“明显反超”具体化为 M¹ 点估计超过 Bare、预设主比较的双侧精确 McNemar p<0.05，且配对 95% CI 下限大于 0。','',
        f"DF-Dormant KV M¹ 为 {m1['successes']}/120，未闭合比例为 {rate(m1['unclosed_thinking_generation_rate'])}。{conclusion}",'',
        '工具与长度口径完全复用原九组诊断定义；未闭合/截断分母为实际助手生成次数，长度包含完整思考、动作及EOS。'
        '原始轨迹与检查点只保留Jindo/OSS，每个分片源归档均完整读回验证；本报告无新增模型调用。','',
        f"冻结池SHA-256：`{final['pool_manifest_sha256']}`。",f"三组最终检查点清单SHA-256：`{metrics['final_manifest_sha256']}`。",'',
        '[指标](../evidence/bfcl_v4_mt/df-v1-dev-metrics.json) · [执行](../evidence/bfcl_v4_mt/df-v1-progress.json) · [配对与停点](../evidence/bfcl_v4_mt/df-v1-decision.json)','']
    (ROOT/'evidence/bfcl_v4_mt/df-v1-decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    path=ROOT/'reports/bfcl_v4_decision_focused_diagnostic.md';path.write_text('\n'.join(lines));return decision


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    while True:
        try:result=report()
        except (FileNotFoundError,PermissionError):
            if not a.wait:raise
            time.sleep(600);continue
        print(json.dumps(result));return

if __name__=='__main__':main()
