"""Render the gated training decision and any released paired evaluation."""
import json
from pathlib import Path

from validate_calibration import FAMILIES, ROOT, validated

r, original=validated()
grid=r['candidates']
passed=[c for c in grid if c['targets_met']]
lock=r['locked']
dest=Path('reports/alfworld_gate2c_v3_results_2026-12-04.md')


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',
            *['| '+' | '.join(row)+' |' for row in rows],'']


def pct(x):
    return f'{x:.2%}'


def cfg(c):
    return [str(c[k]) for k in ('pooling','regularizer','threshold','beta')]


def measures(c):
    return [pct(c[k]) for k in ('min_target','max_off','min_removed_null')]


def shortfall(c):
    return max(0.,(.8-c['min_target'])/.8,(c['max_off']-.05)/.05,(.8-c['min_removed_null'])/.8)


def success(x):
    return f"{x['successes']}/{x['episodes']}"


def valid(x):
    return f"{x['valid_actions']}/{x['turns']}（{pct(x['valid_actions']/x['turns'])}）"


def pair(name, x):
    p=x['paired']
    low,high=p['paired_task_ci95']
    return (name,success(x['reference']),success(x['candidate']),
            f"{100*p['delta']:+.2f}",f"[{100*low:+.2f}, {100*high:+.2f}]",
            f"{p['wins']} / {p['losses']}",f"{p['mcnemar_exact_two_sided_p']:.6g}")


best=lock or min(grid,key=lambda c:(shortfall(c),-c['min_target'],c['max_off']))
title='锁定档' if lock else '距门槛最近的档'
result_line=f'**{len(passed)}/144 档同时通过三项门槛。**'
if lock is None:
    result_line+=' 本轮停在训练分区预检，Gate 2 收口。'
lines=[
    '# Gate 2C-v3 L2-PU 门控与任务级留一','',
    result_line,'',
    f"{title}为 {' / '.join(cfg(best))}，最弱族自唤醒 **{measures(best)[0]}**，最大异族均权 **{measures(best)[1]}**，拔除本族模块后最小空通道均权 **{measures(best)[2]}**。",'',
    '## 训练分区预检','',
    f"单张 {r['device']}。前向、逻辑回归和网格统计耗时 {r['seconds']:.1f} 秒，另有排队与资产传输。复用 Gate 2-Probe 256 条多步无标签背景（SHA-256 {r['inputs']['background_sha256']}）和 182 条冻结正样本（94 个唯一任务）。本族每个留一拟合排除同任务所有正样本，背景同 ID 掩码核对后为零。各模块仅用本族正样本及共享无标签背景拟合，异族评分由完成独立拟合的模块在汇总阶段给出。",'',
    '三种池化都在无标签背景上中心化后单位归一化。head64_tail1_full 对三个位置块分别归一化并拼接，head48 池化截取前 48 个位置。逻辑回归分别对正样本和背景的损失求均值，L2 只作用于权重。所有留一及全量拟合达到梯度 L2 范数低于 1e-6。','',
    '门控仅在活跃模块之间归一化。空集直接复用 BF16 Init KV；单模块直接复用原始 BF16 Step 16 缓存；两个极端均以真实资产逐位核验。热拔除训练预检中报告空活跃集触发精确 Init KV 的比例。','',
    '放行门槛为最弱族均权至少 80%、最大异族均权低于 5%、拔除后最小空通道均权至少 80%。通过时按最弱族自唤醒最高、最大异族均权最低、最小拔除空权最高、网格顺序锁定唯一配置。未通过时，诊断用最近档按最大归一化短缺最小选取。','',
]
lines += table(('池化','λ','概率阈值','β','最弱自唤醒','最大异族均权','最小拔除空权','放行'),[
    (*cfg(c),*measures(c),'通过' if c['targets_met'] else '未过') for c in grid])
lines += [f'## {title}的逐族结果','']
lines += table(('真实任务族',*FAMILIES,'全挂载空权','拔除本族空权','拔除后仅空通道','拔除后逐位回到 Init KV'),[
    (f,*(pct(best['families'][f]['mean_weights'][m]) for m in FAMILIES),
     pct(best['families'][f]['null_weight']),pct(best['families'][f]['removed_null_weight']),
     pct(best['families'][f]['removed_null_only_fraction']),pct(best['families'][f]['removed_exact_init_on_empty_fraction'])) for f in FAMILIES])
if lock:
    summary=ROOT/'paired-summary.json'
    if summary.is_file():
        s=json.loads(summary.read_text())
        refs={'bare':'Bare','naive_concat':'Naive Concat','shared_sink':'Shared-Sink Concat',
              'sink_frozen':'Sink-Frozen Concat','gate2c_v1':'Gate 2C-v1','oracle':'Gate 1B-final Oracle'}
        cols=('参照','参照成功数','候选成功数','候选差值 pp','95% CI pp','胜 / 负','精确 McNemar p')
        lines += ['## MI308X 开发集配对评测','',
                  '两组分别完成 46 分片、92 局。seed 101、冻结模型 revision、初始环境状态以及运行时一致。95% CI 为按任务配对 Bootstrap，20,000 次。','']
        for f in ('overall',*FAMILIES):
            lines += [f"### {'合计' if f=='overall' else f}",'']
            lines += table(cols,[pair(label,s['full'][f][code]) for code,label in refs.items()])
        lines += ['## Heat 热拔除','']
        lines += table(cols,[pair('全挂载，其他 76 局',s['hot']['remaining_76']),
                             pair('全挂载，Heat 16 局',s['hot']['Heat']),
                             pair('Init KV，Heat 16 局',s['hot_heat_vs_init']),
                             pair('Bare，Heat 16 局',s['hot_heat_vs_bare'])])
        lines += [f"Heat 拔除组合法动作 {valid(s['hot']['Heat']['candidate'])}，同硬件 Heat Init KV 合法动作 {valid(s['hot_heat_vs_init']['reference'])}。",'']
        for phase, label in [('full','全挂载'),('hot','Heat 热拔除')]:
            lines += [f'### {label}的权重与精确休眠','']
            data=s['telemetry'][phase]
            lines += table(('真实任务族',*FAMILIES,'空权','w₀=1 的回合','逐位等于 Init KV','额外前向 P50 ms'),[
                (f,*(pct(data[f]['weights_equal_per_episode'][m]) for m in FAMILIES),
                 pct(data[f]['weights_equal_per_episode']['null']),pct(data[f]['all_inactive_turn_fraction']),
                 pct(data[f]['exact_init_turn_fraction']),f"{data[f]['extra_forward_ms']['p50']:.1f}") for f in (*FAMILIES,'overall')])
elif not lock:
    lines += ['未制作开发集评测包，也未提交开发集评测任务。','']
lines += ['两份 ALFWorld 验证分区中的最终未见分区和 Retail 独立测试集保持封存。','']
dest.write_text('\n'.join(lines))
(ROOT/'gate2c-v3-loto.json').write_bytes(original.read_bytes())
