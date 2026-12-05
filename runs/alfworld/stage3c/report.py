"""Report the exposure comparison, train-only collection and Round-2 evaluation."""
from pathlib import Path

from freeze_round2 import ROOT,read
from release import APPROVAL,released

scores=read(ROOT/'paired-summary.json')
collection=read(ROOT/'collection-summary.json')
train=read(ROOT/'training-summary.json')
labels={'bare':'Bare','step16':'无锚定 KV Step 16','step32':'无锚定 KV Step 32','m1':'Round-1 M¹',
        'm2':'Round-2 M²','lora':'Func-Dormant LoRA-182'}
families=('Clean','Heat','Cool','PickTwo','overall')


def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',
            *['| '+' | '.join(row)+' |' for row in rows],'']


def pct(x):
    return f'{x:.2%}'


def family(f):
    return '合计' if f=='overall' else f


def pair(scope,reference,p):
    lo,hi=p['paired_task_ci95']
    return (family(scope),labels[reference],f"{100*p['delta']:+.2f}",f"{p['wins']} / {p['losses']}",
            f"[{100*lo:+.2f}, {100*hi:+.2f}]",f"{p['mcnemar_exact_two_sided_p']:.6g}")


def success(m):
    return f"{m['successes']}/{m['episodes']}"


metrics=scores['metrics']
names=[n for n in labels if n in metrics]
k,n=collection['root_wins'],collection['root_games']
b,d=collection['archived_bare_wins'],collection['archived_bare_games']
value=collection['independent_cohort_fisher_p']
legal,total=train['online_legal']
lines=[
    '# ALFWorld Stage 3-c 曝光量对照与二阶残差','',
    '## 曝光量对照与残差阶梯','',
    '所有开发结果使用同一 92 局、seed 101、模型 revision 和初始环境状态，单卡 MI308X 上各 46 分片。Step 16 使用已保存的无锚定 KV，零额外训练，SHA-256 为 04228849478cd37fd40441ab728eb674ecc7c88b0bd3826a082c0e586c1adf72。','',
    'Step 16 暴露 128 次触发，Step 32 暴露 254 次触发，Round-1 M¹ 暴露 184 次触发和 184 次锚定。128 与 254 档夹住 184 次触发，但与 M¹ 的曝光和优化步数均不相同。该对照检验收益是否出现在较低曝光的保存点，不能单独识别锚定的净效应。','',
]
lines+=table(('任务族',*(labels[n] for n in names)),[
    (family(f),*(success(metrics[n][f]) for n in names)) for f in families])
lines+=['各表以标题中的配置为候选。区间为按目标任务配对 Bootstrap 20,000 次，p 值为双侧精确 McNemar。','']
for name in ('step16','m1','m2'):
    if name in scores['comparisons']:
        lines+=[f'### {labels[name]}','']
        lines+=table(('任务族','参照','差值 pp','胜 / 负','95% CI pp','p 值'),[
            pair(f,ref,p) for f in ('overall',*families[:-1]) for ref,p in scores['comparisons'][name][f].items()])
lines+=['## 挂载 M¹ 的官方训练集采集','',
    '按 seed 17 选取 160 个均衡的新训练游戏，四族各 40 个，排除历史采集计划及两份既有训练池中的任务。每个 Worker 在全部生成中复用同一 32 槽 M¹，根轨迹贪婪，反思与子分支采用 temperature=0.7、top_p=0.95，最多 16 个分支。任务族仅用于分层和结果汇总。','',
    f"M¹ 根成功 {k}/{n}（{pct(k/n)}），历史独立裸学生训练集 {b}/{d}（{pct(b/d)}），双侧 Fisher p={value:.6g}。这是不同训练任务上的独立队列比较。",'',
    f"共有 {collection['tasks_with_verified_flip']} 个失败根任务找到有效翻盘，得到 {collection['unique_triggers']} 条唯一合法异动作修正。Round-2 非 go 修正为 {collection['unique_triggers']-collection['verb_counts'].get('go',0)}/{collection['unique_triggers']}，Round-1 的冻结触发池为 22/182。",'',
]
lines+=table(('任务族','根成功','有翻盘任务','有效翻盘条数','含导航循环的失败根'),[
    (f,f"{m['root_wins']}/{m['games']}",str(m['tasks_with_verified_flip']),str(m['verified_flips']),str(m['failed_root_with_navigation_loop']))
    for f,m in collection['family_stats'].items()])
lines+=table(('首动词','修正条数'),[(v,str(c)) for v,c in sorted(collection['verb_counts'].items())])
c=collection['correction_stats']
lines+=[
    f"在原记录中，{c.get('inadmissible_go_corrected',0)} 条修正针对不可执行的 go；其中 {c.get('repeated_inadmissible_go_corrected',0)} 条对应同一父轨迹内重复出现的同一条非法 go。{c.get('inadmissible_go_changed_to_interaction',0)} 条把非法 go 换成非导航动作。",'',
    '## Round-2 训练与回退','',
    '在冻结 BF16 M¹ 的 32 槽上添加全零 FP32 残差。每步 2 条新修正、2 条 Round-1 回放、4 条原交互锚点，36 步合计 72、72、144 条抽样。使用冻结裸教师、no-think、skip_tokens=0、seed 17、峰值学习率 1e-3、4 步 warmup、余弦尾学习率系数 0.1 和全局梯度裁剪 1.0。','',
    f"训练合法动作 {legal}/{total}（{pct(legal/total)}），末四步唤醒/休眠 KL 为 {train['last_four_wake_kl']:.5f}/{train['last_four_dorm_kl']:.5f}。门控{'通过' if train['eligible'] else '未通过'}。",'',
    '逐位核对零残差起点、FP32 训练残差的 BF16 导出与反向回退。推理检查点仍为一份 32 槽 BF16 KV。从导出值减去归档的有效差分，必要时修正浮点舍入例外，即可逐位恢复 M¹。','',
]
for step,value in train['checkpoints'].items():
    lines += [f"- Step {step} 的 SHA-256 为 {value['sha256']}，回退补丁元素数 {sum(value['rollback']['exception_elements'].values())}。"]
lines += ['', '本地可用 scripts/restore_alfworld_kv.py 对导出的 M² 和对应回退记录执行逐位恢复。回退记录包含子检查点 SHA-256 与父缓存张量的逐位 SHA-256。']
if APPROVAL.is_file() and released(train):
    approval=read(APPROVAL)
    lines += ['', '### 人工放行记录','',
              f"自动门槛保留未通过判定。用户复核训练轨迹后明确授权所列哈希的 Step 36 在 valid_seen 做 46 分片、92 局评测。全程空生成 {approval['empty_completions']} 次，裁剪前梯度峰值 {approval['peak_gradient']:.3f}，末步合法 {approval['last_step_legal'][0]}/{approval['last_step_legal'][1]}。第 35 步唤醒 KL 为 {approval['tail_wake_by_step']['35']:.5f}。去掉第 35 步的三步均值 {approval['wake_mean_excluding_step35_diagnostic']:.5f} 仅用于诊断，自动门槛仍按原四步均值计算。"]
lines+=['','## 合法性与导航循环','']
lines+=table(('条件','合法动作','连续重复同一 go ≥3 局数','两目的地交替 ≥6 局数'),[
    (labels[n],f"{m['valid_actions']}/{m['turns']}（{pct(m['valid_actions']/m['turns'])}）",
     str(m['same_go_ge3']),str(m['alternating_go_ge6']))
    for n in names for m in (metrics[n]['overall'],)])
verbs=('go','take','put','clean','cool','heat')
lines+=table(('条件','全部生成回合',*verbs),[
    (labels[n],str(m['turns']),*(f"{m['first_verbs'].get(v,0)}（{pct(m['first_verbs'].get(v,0)/m['turns'])}）" for v in verbs))
    for n in ('m1','m2','lora') if n in metrics for m in (metrics[n]['overall'],)])
if not released(train):
    lines+=['Round-2 Step 36 未放行，开发集表中只列已完成的参照及 Step 16 对照。','']
lines+=['ALFWorld valid_unseen 与 Retail 独立测试集保持封存。','']
Path('reports/alfworld_stage3c_results.md').write_text('\n'.join(lines))
