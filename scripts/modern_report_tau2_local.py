"""Local counts-only Step 0 report; never starts collection or training."""
import argparse,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];EV=ROOT/'evidence/tau2_local_sim'


def report():
    current=json.loads((EV/'progress.json').read_text())
    if current['status']not in ('local_simulator_gate_failed_report_and_pause','train_probe_complete_report_and_pause'):
        raise PermissionError('Step 0 has not reached an authorized report stop')
    gate_record=json.loads((EV/'determinism-gate.json').read_text());gate=gate_record['gate']
    model=json.loads((EV/'model-staged.json').read_text())
    package=json.loads((EV/'train-only-package.json').read_text())
    inventory=json.loads((EV/'domain-inventory-and-splits.json').read_text())
    lines=['# τ²-Bench 本地冻结用户模拟器 Step 0','',
        '**本轮仅本地模型、仅train，付费外部API为0；全量采集与训练未启动。BFCL test-200及Retail独立测试清单继续封存，八张H20保留。**','',
        '冻结官方源码768f3d8fe8528b4f32a5096f9ed008ae50f48ead。优先32B no-think贪婪用户模拟器，14B学生；'
        '官方τ² Python3.12 CPU父进程通过同机管道调用既有Python3.10/CUDA子进程，BF16、原生SDPA、无Docker、无外部模型调用。'
        '权重及原始轨迹保留Jindo/OSS，软件执行使用tmpfs并归档，避免容器根盘。','',
        '## 冻结角色与物理隔离','',
        '| 官方域 | 主集任务数 | train | dev | 官方test | 本轮train探针 |',
        '|---|---:|---:|---:|---:|---:|',
        '| Retail | 114 | 54 | 20 | 40 | 20 |',
        '| Airline | 50 | 20 | 10 | 20 | 15 |',
        '| Telecom | 114 | 54 | 20 | 40 | 0 |','',
        'Airline/Telecom以seed17从官方train预先隔离dev，官方test不变；Retail保留既有分区。Telecom辅助small/full清单不混入主集。'
        '运行数据目录仅包含选中的Retail20与Airline15个train任务，业务DB及策略单独提供；'
        '官方全量tasks.json仅词法扫描顶层ID，未选中任务不反序列化、不打包、不输入模型，不能将此称为零字节读取原始文件。'
        '受保护Retail独立测试清单未打开。','',
        '## Retail前10题双次重跑','',
        f"完成{gate['pairs']}对，canonical不一致{gate['canonical_mismatches']}对，reward翻转{gate['reward_flips']}对。"
        f"用户格式合格{gate['format_valid']}/{gate['user_messages']}（{100*gate['format_valid_rate']:.2f}%）；质量未通过{gate['quality_failed_tasks']}/10题。",'',
        'canonical包含可见对话、工具参数/观测、生成token IDs、终止原因及官方reward；去除时钟、请求ID并规范化工具ID。'
        '确定性验收学生和用户均no-think贪婪，同一任务同卡双次运行。质量采用程序格式检查加冻结32B贪婪审查，'
        '检查幻觉越权、违背场景约束及提前妥协/STOP；这是模型审查证据，不替代人工质量保证。','']
    profile=gate.get('user_profile')
    if profile:
        lines+=['## 冻结本地客户复核 profile','',
            '本表全部轨迹在review-audit-v3下重新生成：每轮固定两次32B no-think贪婪调用，先生成客户草稿，再根据客户可见对话复核；仅customer_reply进入学生历史。'
            '草稿、复核JSON和原始token序列私有归档，官方reward裁判不变。独立质量裁判显式区分customer/service_agent/hidden_tool，先给理由再给布尔值。',
            f"Profile SHA-256：`{profile['sha256']}`。CPU驱动与GPU适配器身份在每个分片回执单独核验。",'',
            '原始Flash-v2的10对结果单独保留：0 canonical/reward翻转、格式86/86，自动审查标记6/10。'
            '该数字包含已确认的裁判角色误归因，不能表述成6个已证实的客户质量缺陷。原始提前STOP与修复后抗议/转人工的同前缀核验已归档，'
            '该有限校准不计入本表完整验收样本。','']
    else:
        lines+=['质量审查的6/10标记是原本地模型判断。后续同前缀核查同时发现真实提前STOP与裁判将助手错误归给客户的缺陷，'
                '不能将6/10视为人工确认的缺陷数；新冻结profile如运行，必须从头做完整验收，不能改判后拼接旧表。','']
    if not gate['passed']:
        lines+=['**联合验收未通过，未放行多域甜区/翻盘探针。不能报告本地模拟器已验收或估算全量wake产量。**','']
    else:
        final=json.loads((EV/'probe-final.json').read_text());cases=final['cases']
        if len(cases)!=70 or len({(r['domain'],r['task_id'],r['thinking'])for r in cases})!=70:raise ValueError('Need 70 unique selected-model roots')
        sources=final['sources']
        if not sources or {part['shard'] for part in sources}!=set(range(len(sources))):
            raise ValueError('Missing or repeated probe shard')
        selection=sources[0]['model_selection']
        if any(part['model_selection']!=selection or not part['archive']['full_oss_readback_verified']
               for part in sources):
            raise ValueError('Probe model selection or archive receipt differs')
        rates=selection['14b_mode_rates']
        fallback=selection['fallback_32b']
        if set(rates)!={'False','True'} or fallback!=all(rate<.15 for rate in rates.values()):
            raise ValueError('Invalid Qwen3-14B model selection')
        if {row['student_model'] for row in cases}!={('simulator' if fallback else 'student')}:
            raise ValueError('Relay students differ from the frozen model selection')
        selected_model='Qwen3-32B' if fallback else 'Qwen3-14B'
        recovery_path=EV/'probe-context-recovery.json'
        if recovery_path.exists():
            recovery=json.loads(recovery_path.read_text())
            lines+=['## 复盘上下文恢复','',
                f"四个分片因复盘输入重复附带每轮完整前缀而超出模型容量。"
                f"从原始 OSS 归档核验并复用了 {recovery['verified_cached_roots']} 条裸根。"
                '恢复仅在原复盘请求超限时启用，以完整对话中的结束索引表示每轮前缀，'
                '保留原有用户场景、官方评分条件、完整对话和各轮生成。','',
                '恢复中若复盘模型选择已纠正的轮次，后续运行会校验候选是否为真实存在且严格后移的轮次，'
                '格式或轮次不合格时仅重试一次。两次均未得到有效提案时结束该局接力，计为未严格翻盘。'
                '提案校验与重试记录保存在各分片私有归档中。','',
                '各分片恢复回执沿用原始模型及确定性验收配置，来源归档与失败轨迹指纹单独记录。','']
        lineage_path=EV/'probe-lineage-readback.json'
        if lineage_path.exists():
            lineage=json.loads(lineage_path.read_text())
            if lineage['cases_verified']!=len(cases) or lineage['lineage_mismatches']:
                raise ValueError('Recovered relay lineage differs from the reported cases')
            lines+=[f"从 OSS 回读核验了 {lineage['cases_verified']} 条的父轨迹、纠错轮次、终局指纹和分数。"
                f"模型复盘提案重试 {lineage['proposal_retries']} 次，{lineage['valid_after_retry']} 次得到合规提案。"
                ' [回读证据](../evidence/tau2_local_sim/probe-lineage-readback.json)','']
        lines+=['## 多域甜区与depth≤3接力翻盘','',
            '14B先测no-think和Thinking两档；仅两模式聚合裸过率都低于15%才补32B。Thinking温度0.6/top_p0.95/top_k20、局部seed17+turn，'
            '每步完整输出上限1024。接力每次严格重建环境及用户前缀，纠错位置严格后移，最多3处；只以最终官方reward=1计严格翻盘。','',
            f"14B 跨域裸根通过率为 no-think **{rates['False']:.2%}**、Thinking **{rates['True']:.2%}**。"
            f"接力所用学生为 **{selected_model}**。",'',
            '| 域 | 思考模式 | 最终探针学生 | 裸根成功 | 失败分母 | 严格翻盘 | 条件翻盘率 | ≥25% |',
            '|---|---|---|---:|---:|---:|---:|---|']
        counts=[]
        for domain,expected in [('retail',20),('airline',15)]:
            for mode in (False,True):
                rows=[r for r in cases if r['domain']==domain and r['thinking']==mode]
                if len(rows)!=expected:raise ValueError('Train domain/mode coverage differs')
                n=len(rows);success=sum(r['success']for r in rows);fail=n-success;flip=sum(r['strict_flip']for r in rows)
                if flip>fail or any(r['strict_flip']and(r['final_reward']!=1 or not r['corrections']or len(r['corrections'])>3)for r in rows):raise ValueError('Invalid strict flip')
                rate=flip/fail if fail else None;models={r['student_model']for r in rows}
                if len(models)!=1:raise ValueError('Within-mode student changed')
                model_name='Qwen3-14B'if next(iter(models))=='student'else'Qwen3-32B'
                lines.append(f"| {domain.title()} | {'Thinking'if mode else'no-think'} | {model_name} | {success}/{n} | {fail} | {flip} | {100*rate:.2f}% | {'是'if rate>=.25 else'否'} |"if rate is not None else f'| {domain.title()} | {mode} | {model_name} | {success}/{n} | 0 | 0 | — | 无失败样本 |')
                counts.append({'domain':domain,'thinking':mode,'model':model_name,'tasks':n,'root_successes':success,'root_failures':fail,'strict_flips':flip,'conditional_flip_rate':rate})
        total_failures=sum(r['root_failures'] for r in counts)
        total_flips=sum(r['strict_flips'] for r in counts)
        depth_counts={str(depth):sum(row['strict_flip'] and len(row['corrections'])==depth for row in cases)
                      for depth in range(1,4)}
        for row in cases:
            turns=[correction['turn'] for correction in row['corrections']]
            if len(turns)>3 or turns!=sorted(set(turns)):
                raise ValueError('Relay corrections must advance at most three times')
        total_rate=total_flips/total_failures if total_failures else None
        modes={}
        for thinking,label in ((False,'no-think'),(True,'Thinking')):
            failures=sum(row['root_failures'] for row in counts if row['thinking']==thinking)
            flips=sum(row['strict_flips'] for row in counts if row['thinking']==thinking)
            modes[label]={'root_failures':failures,'strict_flips':flips,
                          'conditional_flip_rate':flips/failures if failures else None}
        (EV/'probe-counts.json').write_text(json.dumps({'groups':counts,'model_selection':{'14b_mode_rates':rates,
            'fallback_32b':fallback,'selected_model':selected_model},
            'relay':{'root_failures':total_failures,'strict_flips':total_flips,'conditional_flip_rate':total_rate,
                     'strict_flips_by_success_depth':depth_counts,'by_mode':modes},
            'full_collection_or_training_started':False},indent=2)+'\n')
        if total_rate is not None:
            lines+=['',f"两域两种模式合计 **{total_flips}/{total_failures}（{total_rate:.2%}）** 失败局严格翻盘，"
                f"{'达到' if total_rate>=.25 else '低于'} 25% 门槛。首次成功出现在第 1、2、3 次纠错的局数分别为 "
                f"**{depth_counts['1']}、{depth_counts['2']}、{depth_counts['3']}**。"]
        for label,row in modes.items():
            if row['root_failures']:
                lines+=['',f"{label} 跨域严格翻盘 **{row['strict_flips']}/{row['root_failures']}"
                    f"（{row['conditional_flip_rate']:.2%}）**。"]
        lines+=['','本轮实测单位是翻盘局。80–120 条 wake 的产量还取决于不同局内可提取、去重并通过验收的纠错状态数。'
                '全量采集与训练等待用户拍板。','']
    lines+=['## 证据与限制','',f"Train-only执行包SHA-256：`{package['sha256']}`。",'',
        '每个完成分片的原始train归档均已上传私有OSS并完整回读校验；Mac仅保存统计、角色清单与SHA指纹。'
        '原始轨迹、场景、hindsight及权重不发布到GitHub。独立测试不可用于后续诊断或当前模型选择。','',
        '[确定性门控](../evidence/tau2_local_sim/determinism-gate.json) · [进度](../evidence/tau2_local_sim/progress.json) · '
        '[域与划分证据](../evidence/tau2_local_sim/domain-inventory-and-splits.json) · [模型恢复](../evidence/tau2_local_sim/model-staged.json)','']
    target=ROOT/'reports/tau2_local_sim_step0_probe.md';target.write_text('\n'.join(lines))
    return {'report':str(target),'gate_passed':gate['passed'],'stop':current['status']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    while True:
        try:r=report()
        except (FileNotFoundError,PermissionError):
            if not a.wait:raise
            time.sleep(600);continue
        print(json.dumps(r));return

if __name__=='__main__':main()
