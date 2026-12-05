"""Report train release decisions and any released Stage 3-b paired results."""
from pathlib import Path
from validate_training import ROOT,read

train=read(ROOT/'training-summary.json')
anchors=read(ROOT/'anchor-manifest.json')
paired=ROOT/'paired-summary.json'
data=read(paired) if paired.is_file() else None
families=('Clean','Heat','Cool','PickTwo','overall')
labels={'kv':'Func-Dormant Residual KV-182','lora':'Func-Dormant Joint LoRA-182',
        'unanchored_kv':'Unanchored Unified KV-182','unanchored_lora':'Unanchored Joint LoRA-182',
        'sequential_lora':'Sequential LoRA-182','bare':'Bare','pooled_kv34':'Pooled KV-34',
        'shared_sink':'Shared-Sink Concat','oracle':'Gate 1B-final Oracle'}


def table(headers,rows):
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
            f"[{100*lo:+.2f}, {100*hi:+.2f}]",f"{m['mcnemar_exact_two_sided_p']:.6g}")


source=anchors['source_audit']
lines=[
    '# ALFWorld Stage 3-b 函数级休眠锚定','',
    '## 训练集与锚定集','',
    f"从 {sum(v['successful_branches'] for v in source.values())} 个已归档训练成功分支提取锚点。回滚子分支的第 0 步被排除；保留随后的合法交互动作及根成功轨迹的合法交互动作。按任务 ID 与 prompt SHA-256 去重，并排除与冻结触发集同任务同 prompt 的状态。按 seed 17 分层抽取 182 条。锚点的教师与学生 prompt 完全相同，直接来自无反思正常步。",'',
    f"锚定池 SHA-256 为 {anchors['anchor_sha256']}。复用 Stage 3-a 的触发池，SHA-256 为 {anchors['wake_sha256']}。",'',
    f"入选锚点中 {sum(r['depth']==0 for r in anchors['provenance'])} 条来自根成功轨迹，{sum(r['depth']>0 for r in anchors['provenance'])} 条来自回滚后的正常延续步。",'',
]
lines+=table(('首动词','合格唯一状态','选中锚点'),[
    (v,str(anchors['eligible_by_verb'][v]),str(n)) for v,n in anchors['selected_by_verb'].items()])
lines+=['## 八卡训练验收','',
        '两组各用 8 张 MI308X。每步 ranks 0–3 取 4 条触发样本，ranks 4–7 取 4 条锚点，等权同步梯度。46 步分别抽样 184 次，每个池完整遍历 182 条后各抽取下一轮 2 条。逐 rank 日志核验两组抽样索引和生成种子完全相同。两组均使用冻结裸教师、no-think、skip_tokens=0、4 步 warmup、余弦衰减至峰值 0.1 及全局梯度裁剪 1.0。KV 和 LoRA 的峰值学习率按设计分别为 2e-3 与 1e-4。','']
lines+=table(('配置','总体合法动作','触发合法动作','锚定合法动作','末四步唤醒 KL','末四步休眠 KL','裁剪前梯度峰值','门控'),[
    (labels[name],f"{s['admissible_actions']}/368（{pct(s['admissible_actions']/368)}）",
     f"{s['valid_wake']}/184",f"{s['valid_dorm']}/184",f"{s['last_four_wake_kl']:.5f}",
     f"{s['last_four_dorm_kl']:.5f}",f"{s['peak_gradient']:.3f}",'通过' if t['eligible'] else '未过')
    for name,t in train.items() for s in (t['scores'],)])
lines+=['放行须同时满足全程合法率至少 90%、末四步唤醒 KL 均值低于 0.25、末四步休眠 KL 均值低于 0.15。','']
for name,t in train.items():
    reasons={'legality':'整体合法率','wake_kl':'唤醒 KL','dorm_kl':'休眠 KL'}
    rejected=[reasons[k] for k,v in t['gate_checks'].items() if not v]
    lines += [f"- {labels[name]} 的 Step 23 和 Step 46 均已保存。"+(f" 该组未达到 {'、'.join(rejected)} 门槛。" if rejected else '')]
lines+=['','## 训练在线首动词','']
lines+=table(('配置','半批','go','take','put','clean','cool','heat','open'),[
    (labels[name],stream,*[str(c.get(v,0)) for v in ('go','take','put','clean','cool','heat','open')])
    for name,t in train.items() for stream,c in t['scores']['action_verbs_by_stream'].items()])
if data:
    names=[n for n in labels if n in data['metrics']]
    lines += ['## Step 46 开发集验收','',
              '每个放行组评测同一批 92 局，各 46 分片，采用 MI308X、同模型版本、初始环境状态和 seed 101 配对。95% CI 按任务配对 Bootstrap 20,000 次，p 值为双侧精确 McNemar。','']
    lines+=table(('任务族',*(labels[n] for n in names)),[
        (label(f),*(success(data['metrics'][n][f]) for n in names)) for f in families])
    cols=('任务族','参照','差值 pp','胜 / 负','95% CI pp','p 值')
    for n in ('kv','lora'):
        if n in data['comparisons']:
            lines += [f'### {labels[n]}','']
            lines += table(cols,[pair(f,labels[k],m) for f in ('overall',*families[:-1])
                                 for k,m in data['comparisons'][n][f].items()])
    if 'kv_vs_lora' in data['comparisons']:
        lines += ['### 休眠 KV 相对休眠 LoRA','']
        lines += table(cols,[pair(f,labels['lora'],data['comparisons']['kv_vs_lora'][f]) for f in ('overall',*families[:-1])])
    lines += ['## 开发集首动词与往返循环','',
              '首动词按全体生成回合统计。两目的地按相同命令交替至少 6 步记为往返循环。','']
    verbs=('go','take','put','clean','cool','heat','open')
    lines += table(('配置','合法动作','go 占比',*verbs,'往返循环局数','同命令连发 ≥3 局数'),[
        (labels[n],f"{m['valid_actions']}/{m['turns']}（{pct(m['valid_actions']/m['turns'])}）",
         pct(a['first_verbs'].get('go',0)/m['turns']),*[str(a['first_verbs'].get(v,0)) for v in verbs],
         str(a['episodes_with_alternating_go_ge6']),str(a['episodes_with_same_go_ge3']))
        for n in names for m in (data['metrics'][n]['overall'],) for a in (m['actions'],)])
else:
    if not any(t['eligible'] for t in train.values()):
        lines+=['训练门槛未放行两组 Step 46，开发集评测提交数为 0。','']
lines+=['ALFWorld valid_unseen 与 Retail 独立测试集保持封存。','']
Path('reports/alfworld_stage3b_results.md').write_text('\n'.join(lines))
