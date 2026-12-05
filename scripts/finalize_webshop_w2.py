"""Render completed W2 evidence into the report and handoff; never launch jobs."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];EV=ROOT/'evidence/webshop/stage2'
LABELS={'bare':'Bare（W1复用）','dormant-kv':'Dormant KV','unanchored-kv':'Unanchored KV',
 'dormant-lora':'Dormant LoRA','unanchored-lora':'Unanchored LoRA','offline-sft-lora':'Offline SFT LoRA'}
def pct(n):return f'{100*n:.2f}%'
def ci(value,scale=1):return '['+', '.join(format(v*scale,'.2f' if scale!=1 else '.4f') for v in value)+']'
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])

def main():
    assert not (EV/'completion.json').exists(),'Already finalized; use numerical summarizers to recompute evidence, not append duplicate report sections'
    cohorts=json.loads((EV/'cohort-results.json').read_text());groups=cohorts['groups']
    train=json.loads((EV/'training-summary.json').read_text());paired=json.loads((EV/'paired-summary.json').read_text())
    assert train['all_training_complete'] and len(groups)==6 and all(g['episodes']==100 for g in groups.values())
    success_table=table(['组别','严格成功','成功率95%CI','平均score','均分95%CI'],[
        [LABELS[g],f"{r['successes']}/100（{pct(r['strict_success_rate'])}）",ci(r['strict_success_ci95'],100),
            f"{r['mean_score']:.6f}",ci(r['mean_score_ci95'])] for g,r in groups.items()])
    comparisons=table(['配对比较 A − B','胜/负','成功率差 pp [95%CI]','McNemar p（Holm10）','均分差 [95%CI]','置换 p（Holm10）'],[
        [f"{LABELS[r['a']]} − {LABELS[r['b']]}",f"{r['paired_wins']}/{r['paired_losses']}",
            f"{r['success_difference']*100:+.2f} {ci(r['success_difference_ci95'],100)}",
            f"{r['mcnemar_exact_two_sided_p']:.5g}（{r['mcnemar_holm10_p']:.5g}）",
            f"{r['mean_score_difference']:+.4f} {ci(r['mean_score_difference_ci95'])}",
            f"{r['paired_permutation_two_sided_p']:.5g}（{r['permutation_holm10_p']:.5g}）"] for r in paired['comparisons']])
    behavior=table(['组别','格式/合法','购买局数（比例）','search占比','导航占比','未购买耗尽15步','重复查询局'],[
        [LABELS[g],f"{pct(r['format_compliance'])}/{pct(r['legal_action_rate'])}",
            f"{r['buy_episodes']}（{pct(r['buy_episode_share'])}）",pct(r['action_shares']['search']),
            pct(r['action_shares']['click[Back/Next/Prev]']),r['exhausted_without_purchase_episodes'],r['repeated_identical_query_episodes']]
        for g,r in groups.items()])
    categories=('search','click[product]','click[option]','click[Buy Now]','click[details]','click[Back/Next/Prev]')
    actions=table(['组别',*categories],[[LABELS[g],*[f"{r['action_types'].get(c,0)}（{pct(r['action_shares'][c])}）" for c in categories]] for g,r in groups.items()])
    training=table(['组别','在线合法率','末4步wake/dorm loss','裁剪前梯度峰值','空生成','参考门槛'],[
        [LABELS[g],'-' if r['online_legal_action_rate'] is None else pct(r['online_legal_action_rate']),
         f"{r['last_four_wake_loss']:.5f}/"+('-' if r['last_four_dorm_loss'] is None else f"{r['last_four_dorm_loss']:.5f}"),
         f"{r['preclip_gradient_peak']:.5f}",'-' if r['visible_empty_generations'] is None else r['visible_empty_generations'],
         '不适用（CE）' if r['reference_gate_passed'] is None else ('通过' if r['reference_gate_passed'] else '未通过，仅参考')]
        for g,r in train['groups'].items()])
    path=ROOT/'reports/webshop_stage2_results.md';text=path.read_text();text=text.replace(
        '截至2026-12-06，五组训练已提交，正式训练后dev结果尚未产生。',
        '截至2026-12-06，五组47步训练与固定Step47的500条dev评测已完成，全部结果已回收；当前暂停。')
    text=text.split('## 当前执行状态')[0]
    text+='## 完整训练验收\n\n'+training+'\n\n所有五组有限、无持续空生成崩塌，均按预设Step47放行。参考KL/合法率没有用于挑选组别或检查点。五组188次wake行号、顺序和种子逐条相同，24/47步权重均保存。Offline行是completion CE，不应解读为KL。\n\n'
    text+='## 固定100局dev结果\n\n'+success_table+'\n\nCI为任务级percentile Bootstrap；成功率区间单位为百分数，均分范围0到1。Bare是W1原始归档，没有重跑。\n\n'
    text+='## 十项预设配对比较\n\n'+comparisons+'\n\nBootstrap 20000次、seed17；二元成功用双侧精确McNemar，连续得分用配对差值CI及双侧sign-flip置换。所有原始p和同一10项检验族的Holm校正p同时报告；不以单项未校正p替代整体证据。\n\n'
    text+='## dev完整行为表\n\n'+behavior+'\n\n'+actions+'\n\n动作占比以全部执行步为分母，非法/未解析步另计，六类之和可能小于100%。购买局数指至少一次合法Buy Now，不能等同于严格成功。重复查询沿用W1完全相同字符串口径。\n\n'
    text+='## 结果解释与边界\n\n'
    for r in paired['comparisons'][:2]:
        text+=f"{LABELS[r['a']]}相对{LABELS[r['b']]}，严格成功率差{r['success_difference']*100:+.2f} pp，95%CI {ci(r['success_difference_ci95'],100)} pp；McNemar原始p={r['mcnemar_exact_two_sided_p']:.5g}，Holm10 p={r['mcnemar_holm10_p']:.5g}。\n\n"
    text+='这些是原100局dev结果，不能代替封存测试结论。wake池没有Buy Now修正，购买行为的变化应结合dorm中的购买锚点和完整动作分布解释。匹配触发次数并不等于匹配所有优化因素：锚定组梯度为0.5 wake + 0.5 dorm，无锚点组为wake均值；载体对比还包含KV中性前缀与零LoRA初始条件差异。Offline为同池单步SFT+Rehearsal，未声称完整复现LEAFE。\n\n'
    text+='## 归档与停止状态\n\n[训练汇总](../evidence/webshop/stage2/training-summary.json) · [六组dev行为](../evidence/webshop/stage2/cohort-results.json) · [配对统计](../evidence/webshop/stage2/paired-summary.json) · [冻结协议](../evidence/webshop/stage2/protocol.json)。完整运行输出与固定Step47权重留在项目授权OSS中，公开记录不含原始训练池、轨迹或权重。\n\nW2完成后暂停；不新增训练，不启动W3，不打开WebShop test或Retail独立测试。ALFWorld仍正式封口，Retail仍暂停。\n'
    path.write_text(text)
    p=ROOT/'README.md';s=p.read_text();begin=s.index('## 当前执行：WebShop W2');end=s.index('## 已归档：WebShop W1-ext',begin)
    s=s[:begin]+'## 最新结果：WebShop W2 完成并暂停（2026-12-06）\n\n五组47步训练与固定Step47的500条dev评测全部完成，原100题逐任务配对；Bare 5/100直接复用W1。\n\n'+success_table+'\n\n完整报告含10项预设配对检验、95%CI、训练验收及购买/搜索/导航行为。W2已暂停，不启动W3或测试；ALFWorld封口，Retail暂停。\n\n[W2报告](reports/webshop_stage2_results.md) · [配对结果](evidence/webshop/stage2/paired-summary.json) · [接手文档](docs/HANDOFF.md)\n\n'+s[end:];p.write_text(s)
    p=ROOT/'docs/HANDOFF.md';s=p.read_text();s=s[s.index('\n\n')+2:]
    s='> 当前状态（2026-12-06）：WebShop W2已完成，五组47步训练、500条dev评测与配对统计已归档，当前暂停；测试封存，不自动启动W3。\n\n'+s
    pos=s.index('## WebShop W2 当前执行入口')
    s=s[:pos]+'## WebShop W2 完成结果\n\n'+success_table+'\n\n[正式报告](../reports/webshop_stage2_results.md)包含完整训练门槛、10项预设比较、置信区间和六类动作行为。用户后续另行指定前不得启动W3、重跑dev或解封测试。以下为本轮实际执行方法，保留供复算，不是待执行指令。\n\n'+s[pos:]
    s=s.replace('## WebShop W2 当前执行入口','## WebShop W2 复算入口',1)
    p.write_text(s)
    (EV/'completion.json').write_text(json.dumps({'completed':True,'training_groups':5,'dev_episodes':500,
        'bare_reused':True,'webshop_test_sessions':0,'retail_independent_test_read':False,'w3_started':False,
        'post_stage_state':'paused'},indent=2)+'\n')

if __name__=='__main__':main()
