"""Render the Stage 3-a training checks and paired developer results."""
from pathlib import Path
from validate_training import ROOT, lines as load_rows, read

train=read(ROOT/'training-summary.json')
data=read(ROOT/'paired-summary.json')
families=('Clean','Heat','Cool','PickTwo','overall')
labels={'kv':'Unified Residual KV-182','lora':'Joint LoRA-182','sequential_lora':'Sequential LoRA-182',
        'bare':'Bare','pooled_kv34':'Pooled KV-34','shared_sink':'Shared-Sink Concat','oracle':'Gate 1B-final Oracle'}

def table(headers, rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',
            *['| '+' | '.join(row)+' |' for row in rows],'']

def pct(x):
    return f'{x:.2%}'

def label(f):
    return '合计' if f=='overall' else f

def success(x):
    return f"{x['successes']}/{x['episodes']}"

def pair(scope,name,m):
    lo,hi=m['paired_task_ci95']
    return (label(scope),name,f"{100*m['delta']:+.2f}",f"{m['wins']} / {m['losses']}",
            f'[{100*lo:+.2f}, {100*hi:+.2f}]',f"{m['mcnemar_exact_two_sided_p']:.6g}")

names=[k for k in labels if k in data['metrics']]
mixed=read(ROOT/'mixed-manifest.json')
corrections=load_rows(ROOT/'mixed-182.jsonl')
go_corrections=sum(row['corrected_action'].startswith('go to ') for row in corrections)
lines=[
    '# Stage 3-a 无标签混合流的统一残差 KV 与联合 LoRA','',
    f"同一份混合池包含 **182 条**、94 个唯一训练任务，源文件逐一核验 SHA-256，移除 family 字段后按 seed 17 打乱。混合文件 SHA-256 为 {mixed['input_sha256']}。",'',
    f"冻结标注中 {go_corrections}/182（{pct(go_corrections/182)}）条修正动作是 go to。在线蒸馏在学生当步生成的动作序列上计算完整 Forward KL。",'',
    '## 八卡训练验收','',
    '两组各使用 8 张 MI308X，训练 32 步，按 23 步一轮处理全部样本。第 23 步使用 6 条尾批，实际 254 次抽样。逐 rank 日志核实两组的行索引和采样种子完全相同。均使用 no-think、skip_tokens=0、4 步 warmup、余弦衰减至峰值的 0.1 及全局梯度裁剪 1.0。','',
    '统一 KV 的 2,359,296 个参数覆盖全部 32 槽，初始化使用 Gate 1B-v2b 同一中性提示缓存。教师为冻结裸骨干。联合 LoRA 使用 rank 16、alpha 32 和有效权重 EMA 0.01。两组峰值学习率分别为 2e-3 与 1e-4。','',
]
lines+=table(('配置','在线合法动作','末四步 Forward KL','裁剪前梯度峰值','封存检查点','开发评测资格'),[
    (labels[n],f"{m['scores']['admissible_actions']}/{m['scores']['samples']}（{pct(m['scores']['admissible_actions']/m['scores']['samples'])}）",
     f"{m['scores']['last_four_kl']:.5f}",f"{m['scores']['peak_gradient']:.3f}",'Step 16、Step 32',
     ('通过' if m['eligible'] else '未过') if m['kv_gate_applies'] else '预设联合对照')
    for n,m in train.items()])
lines += ['统一 KV 的三条门槛为全程在线合法动作率至少 90%、末四步 Forward KL 小于 0.25、裁剪前梯度峰值小于 20。','']
for n,m in train.items():
    lines += [f"- {labels[n]} 训练回执 {m['training_task_id']}。Step 16 SHA-256 {m['checkpoints']['16']['sha256']}，Step 32 SHA-256 {m['checkpoints']['32']['sha256']}。"]
lines += ['', '## 开发集成功率','',
    '每组 Step 32 共 46 分片、92 局。评测环境保持 MI308X、seed 101、同模型 revision、冻结开发集与初始环境状态、no-think 及环境反馈。','',
    '历史 Sequential LoRA-182 的四份训练源文件 SHA-256 与本轮一致。该对照经过四个 16 步阶段，总计 64 个更新，并逐阶段重置优化器。与本轮的比较为既有训练配方之间的同池比较。','']
lines+=table(('任务族',*(labels[k] for k in names)),[
    (label(f),*(success(data['metrics'][n][f]) for n in names)) for f in families])
lines+=['## 配对差值','',
        '胜负分别表示候选成功而参照失败、候选失败而参照成功。95% CI 按任务配对 Bootstrap 20,000 次，p 值为双侧精确 McNemar。逐族比较用于诊断，未作多重比较调整。','']
cols=('任务族','参照','差值 pp','胜 / 负','95% CI pp','p 值')
for n in ('kv','lora'):
    if n in data['comparisons']:
        lines += [f'### {labels[n]}','']
        lines += table(cols,[pair(f,labels[k],m) for f in ('overall',*families[:-1])
                             for k,m in data['comparisons'][n][f].items()])
if 'kv_vs_lora' in data['comparisons']:
    lines+=['### 统一 KV 相对联合 LoRA','']
    lines+=table(cols,[pair(f,labels['lora'],data['comparisons']['kv_vs_lora'][f]) for f in ('overall',*families[:-1])])
lines+=['## 合法动作与导航行为','',
        '合法动作由 TextWorld 当步 admissible command 判定。首动词按全部已生成回合统计，未提取到动作单列。同一 go 命令连发至少 3 次、两目的地交替至少 6 步作为循环迹象。连续 go 至少 5 步仅表示持续导航。','']
lines+=table(('路线','合法动作','首动词 go','连续 go ≥5 局数','重复同一 go ≥3 局数','两目的地交替 ≥6 局数'),[
    (labels[n],f"{m['valid_actions']}/{m['turns']}（{pct(m['valid_actions']/m['turns'])}）",
     pct(m['actions']['first_verbs'].get('go',0)/m['turns']),*(str(m['actions'][k]) for k in
         ('episodes_with_navigation_run_ge5','episodes_with_same_go_ge3','episodes_with_alternating_go_ge6')))
    for n in names for m in (data['metrics'][n]['overall'],)])
verbs=sorted({v for n in names for v in data['metrics'][n]['overall']['actions']['first_verbs']})
lines+=table(('已生成动作首动词',*(labels[n] for n in names)),[
    (v,*(str(data['metrics'][n]['overall']['actions']['first_verbs'].get(v,0)) for n in names)) for v in verbs])
lines+=['动作统计按成功与失败、按任务族分组，见配对结果 JSON。训练在线抽样的非法动作首动词见训练摘要。','',
        'ALFWorld valid_unseen 与 Retail 独立测试集保持封存。','']
dest=Path('reports/alfworld_stage3a_results.md')
dest.write_text('\n'.join(lines))
