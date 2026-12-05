"""Verify the completed single-card output and render the diagnostic report."""
import json
from pathlib import Path
from statistics import mean, median

root = Path(__file__).parent
worker = root / 'diagnostic/w00'
source = worker / 'retrieved/output/smoke/gate2-probe.json'
report = Path('reports/alfworld_gate2_probe_2026-12-04.md')
data = json.loads(source.read_text())
plan = json.loads((worker/'plan.json').read_text())
status = json.loads((worker/'status.json').read_text())
boot = json.loads((worker/'retrieved/output/bootstrap-status.json').read_text())
assert status['stage']=='finished' and status['exit_code']==boot['exit_code']==0
assert status['attempt_id']==boot['attempt_id']
assert data['split']=='train' and 'MI308X' in data['device'] and data['visible_gpus']==1
assert data['positive_count']==182 and data['background_count']==256
assert data['spec']['background_sha256']==plan['background_sha256'] and data['spec']['checkpoints']==plan['checkpoints']
assert data['spec']['cohorts']==plan['cohorts'] and data['spec']['seed']==17
families=data['family_order']
samples=[len(data['positive_steps'][f]) for f in families]
assert dict(zip(families,samples))=={'Clean':49,'Cool':47,'Heat':43,'PickTwo':43}
layers=data['query_layers']
attention=data['attention']
variants=('cosine','zca_0.01','zca_0.1')
assert len(attention['layers'])==len(layers)==36
assert len(attention['top_active_heads']['heads'])==12
for matrix in (*attention['layers'],attention['all_layers'],attention['layers_24_35'],attention['top_active_heads']):
    for mode in ('absolute','conditional'):
        values=matrix[mode]
        assert len(values)==4 and all(len(row)==4 and all(0<=x<=1 for x in row) for row in values)
        if mode=='conditional':
            assert all(abs(sum(row)-1)<1e-6 for row in values)
for layer in layers:
    assert set(layer)==set(variants)
    for m in layer.values():
        for field in ('prototype','nearest_neighbor'):
            cells=m[field]['confusion']
            assert len(cells)==4 and all(len(row)==4 and sum(row)==n for row,n in zip(cells,samples))
        assert abs(m['sep']-(m['within_cosine']-m['between_cosine']))<1e-7
gates=data['fusion_candidates']
assert len(gates)==24
expected={(p,r,t,b) for p in ('full','task_history_observation') for r in (.01,.1)
          for t in ('p20_p85','p15_p90') for b in (.02,.03,.05)}
assert {(c['pooling'],c['ridge'],c['rule'],c['beta']) for c in gates}==expected
for c in gates:
    assert all(t['threshold']< t['positive_p50']<=1 for t in c['thresholds'])
    for row in c['families']:
        assert abs(sum(row['mean_weights'])+row['null_weight']-1)<1e-6
    assert c['targets_met']==(c['min_target']>=.8 and c['max_off']<.05 and c['min_removed_null']>=.8)
assert data['targets_met']==any(c['targets_met'] for c in gates)


def pct(x):
    return f'{x:.2%}'


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',
            *['| '+' | '.join(row)+' |' for row in rows],'']


def acc(layer, variant, metric='prototype'):
    return layers[layer][variant][metric]['accuracy']


def shortfall(c):
    return max(0.,(.80-c['min_target'])/.80,(c['max_off']-.05)/.05,(.80-c['min_removed_null'])/.80)


def config(c):
    return [c['pooling'],str(c['ridge']),c['rule'],str(c['beta'])]


def metrics(c):
    return [pct(c[k]) for k in ('min_target','max_off','min_removed_null')]


def diag(m):
    return mean(row[i] for i,row in enumerate(m['conditional']))


closest=min(gates,key=lambda c:(shortfall(c),-c['min_target'],c['max_off']))
best_awake=max(gates,key=lambda c:c['min_target'])
candidates=[(i,v) for i in range(36) for v in variants]
best_sep=max(candidates,key=lambda p:layers[p[0]][p[1]]['sep'])
best_q=max(candidates,key=lambda p:acc(*p))
high_q=max((p for p in candidates if p[0]>=20),key=lambda p:acc(*p))
best_attention=max(range(24,36),key=lambda i:diag(attention['layers'][i]))
pass_count=sum(c['targets_met'] for c in gates)
steps=[s for group in data['positive_steps'].values() for s in group]
bg=data['spec']
lines=[
    '# ALFWorld Gate 2-Probe 单卡训练分区诊断','',
    '## 结果','',
    f"**{pass_count}/24 档白化原型配置通过全部门控。** 距门槛最近的档为 {' / '.join(config(closest))}，最弱自唤醒 **{pct(closest['min_target'])}**，最大异族均权 **{pct(closest['max_off'])}**，拔除后最小空权 **{pct(closest['min_removed_null'])}**。",'',
    f"末位置 Query 的留一最近原型最高准确率为 **{pct(acc(*best_q))}**（第 {best_q[0]} 层，{best_q[1]}）。第 20–35 层的最高值为 **{pct(acc(*high_q))}**（第 {high_q[0]} 层，{high_q[1]}）。全层最高类内减类间余弦出现在第 {best_sep[0]} 层（{best_sep[1]}）。",'',
    f"在共享汇点的四模块缓存中，第 24–35 层内容条件化矩阵的平均对角权重为 **{pct(diag(attention['layers_24_35']))}**，高层最高点是第 {best_attention} 层的 **{pct(diag(attention['layers'][best_attention]))}**，12 个最高内容活动层头汇总为 **{pct(diag(attention['top_active_heads']))}**。",'',
    '## 数据与口径','',
    f"单张 {data['device']}，冻结 Qwen3-8B revision {plan['model_revision']}。前向和统计耗时 {data['seconds']:.1f} 秒，另有排队与模型传输。四份冻结正样本共 182 条，覆盖 {bg['positive_unique_tasks']} 个训练任务。从 {bg['background_pool_tasks']} 个官方训练根轨迹的 {bg['background_pool_size']} 个合格历史状态中，以 seed 17 不放回抽取 256 个背景状态，覆盖 {bg['background_sample_unique_tasks']} 个任务。筛选步数至少 2，按任务 ID 与正样本去重，背景抽样与白化均不读取族标签。",'',
    f"正样本中第 1 步有 {steps.count(1)} 条，步数中位数为 {median(steps):g}。背景步数中位数为 {median(data['background_steps']):g}。两组均包含真实交互历史，未按步数逐一匹配。留一单位为状态，来自同一任务的其他状态可以留在原型中。阈值按本族训练集留一分数的分布标定。",'',
    '正式评测的硬门槛为自唤醒至少 80%、最大异族均权低于 5%、拔除后最小空权至少 80%。本轮评测提交数为 0，两份 ALFWorld 验证分区均未读入。','',
    '## 探针 1 · 逐层 Query','',
    f"捕获裸骨干完整 prompt 决策位置的 post-RoPE Query 并拼接 32 个头。正样本最后 token ID 为 {data['last_token_ids']}。每格依次是留一最近原型、留一最近样本准确率与类内减类间余弦。白化只在多步背景上拟合。",'',
]
lines += table(('解码器层（从 0 起）','原始余弦','ZCA λ=0.01','ZCA λ=0.1'),[
    (str(l),*(f"{pct(acc(l,v))} / {pct(acc(l,v,'nearest_neighbor'))} / {layers[l][v]['sep']:.4f}" for v in variants))
    for l in range(36)])
lines += [
    '## 探针 1 · 原生内容注意力','',
    '四份 lr_keys=0.03、Step 16 检查点同时挂载，共用一个冻结槽 0，其余四组各 31 个内容槽在同一分母竞争。用实际 post-RoPE Q/K 和 GQA 缩放在 FP32 重算末位置注意力。绝对注意力以整个可见缓存和 prompt 为分母，内容条件化按每行四模块总内容质量重新归一化。Top 12 层头按总体内容质量选择。','',
]
for title,m in [('第 24–35 层绝对注意力',attention['layers_24_35']['absolute']),
                ('第 24–35 层内容条件化权重',attention['layers_24_35']['conditional']),
                ('Top 12 活跃层头内容条件化权重',attention['top_active_heads']['conditional'])]:
    lines += [f'### {title}','']
    lines += table(('真实任务族',*families),[(f,*map(pct,row)) for f,row in zip(families,m)])
lines += [
    '逐层矩阵及各层头编号见 JSON。Query 可分性衡量任务信息能否读出。内容注意力衡量这四份已训练模块对该信息的实际使用。','',
    '## 探针 2 · 多步背景白化融合','',
    '用无标签背景拟合均值与正则化协方差逆平方根。对比完整 prompt 池化，以及只池化任务、历史和当前观测。后者排除 Available commands 起的整个尾部。每个模块独立用本族样本拟合原型，采用正样本留一分位数与背景分位数的中点阈值，再钳制到严格小于正样本中位数。','',
]
lines += table(('池化','λ','阈值','β','最弱自唤醒','最大异族均权','拔除后最小空权','通过'),
               [(*config(c),*metrics(c),'是' if c['targets_met'] else '否') for c in gates])
lines += ['### 距门槛最近的配置','',
          '以三项指标中最大的归一化短缺计算距离。','',
          f"最弱自唤醒最高的一档为 {' / '.join(config(best_awake))}，三项观测依次为 {'、'.join(metrics(best_awake))}。",'']
lines += table(('真实任务族',*families,'全挂载空权','拔除本族后空权','本族阈值'),[
    (f,*map(pct,row['mean_weights']),pct(row['null_weight']),pct(row['removed_null']),f"{t['threshold']:.5f}")
    for f,row,t in zip(families,closest['families'],closest['thresholds'])])
lines += ['各档完整权重矩阵、阈值和空通道数据，以及逐层分类混淆矩阵，均见 JSON。','']
report.write_text('\n'.join(lines))
(root/'gate2-probe.json').write_bytes(source.read_bytes())
