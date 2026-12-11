"""Render the completed fixed dev matrix; never release or run test."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ORDER=('Bare','Text Playbook','Unanchored KV','Dormant KV M1','Dormant KV M2',
    'Unanchored LoRA','Dormant LoRA','Offline SFT KV','Offline SFT LoRA')
CATEGORIES=('Base','Long-Context','Missing Functions','Missing Parameters')


def main():
    metrics_file=ROOT/'evidence/bfcl_v4_mt/thinking-dev-metrics.json';metrics=json.loads(metrics_file.read_text())
    execution_file=ROOT/'evidence/bfcl_v4_mt/thinking-dev-progress.json';execution=json.loads(execution_file.read_text())
    if (metrics['status']!='complete_report_and_pause_required'or metrics['tasks_verified']!=1080
            or execution['status']!='dev_complete_report_required'or execution['dev_tasks_verified']!=1080
            or execution['running_shards']!=0 or execution['failed_shards']
            or metrics['final_manifest_sha256']!=execution['final_manifest_sha256']
            or set(metrics['groups'])!=set(ORDER)or metrics['test_tasks_read']!=0
            or metrics['new_model_inference_requests']!=0 or metrics['raw_local_files_created']!=0):
        raise PermissionError('Full verified dev matrix and diagnostics required; test remains sealed')
    definition=ROOT/'src/dormant_kv/benchmark_dev_metrics.py'
    if hashlib.sha256(definition.read_bytes()).hexdigest()!=metrics['metric_definition_sha256']:raise ValueError('Diagnostic definitions changed')
    for group in ORDER:
        value=metrics['groups'][group];overall=value['overall'];parts=value['categories']
        if (not value['complete']or overall['tasks']!=120 or overall['successes']!=execution['groups'][group]['successes_verified']
                or any(parts[c]['tasks']!=30 for c in CATEGORIES)
                or sum(parts[c]['successes']for c in CATEGORIES)!=overall['successes']
                or {r['shard']for r in metrics['source_archives'][group]}!=set(range(8))):
            raise ValueError('Group, category, or source coverage mismatch')
    def rate(v):return '—'if v is None else f'{100*v:.2f}%'
    def score(v):return f"{v['successes']}/{v['tasks']}（{rate(v['success_rate'])}）"
    text=['# BFCL-V4 九组 dev 完整结果（2026-12-11）','',
        '**最终九组×120题、共1,080条评测及逐轨迹诊断全部完成。按用户要求停止后续实验并等待决策，test-200未解封、未运行。八张H20占卡任务保留。DeepPlanning已正式关闭。**','',
        '固定官方四类Base、Long-Context、Missing Functions、Missing Parameters；每类dev30题，同一120题供九组配对。基座Qwen3-14B Thinking，单步完整思考与输出上限1024 tokens，temperature=0.6、top_p=0.95、top_k=20、seed=17；仅使用预设最终检查点，没有依据dev选择检查点或修改训练。','',
        '## 严格成功率','',
        '| 组别 | 总体 /120 | Base /30 | Long-Context /30 | Missing Functions /30 | Missing Parameters /30 |',
        '|---|---:|---:|---:|---:|---:|']
    for group in ORDER:
        value=metrics['groups'][group];text.append('| '+group+' | '+score(value['overall'])+' | '+' | '.join(score(value['categories'][c])for c in CATEGORIES)+' |')
    text+=['','## 工具格式、思考完整性与生成长度','',
        '| 组别 | 工具纯语法合法率 | 执行器接受率 | 思考未闭合 /生成 | 截断标记 /生成 | 平均token /生成 | 平均token /任务 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for group in ORDER:
        v=metrics['groups'][group]['overall']
        text.append('| '+group+' | '+' | '.join(rate(v[k])for k in ('tool_syntax_valid_rate','executor_acceptance_rate','unclosed_thinking_generation_rate','truncated_generation_rate'))+
            f" | {v['mean_generated_tokens_per_generation']:.1f} | {v['mean_generated_tokens_per_task']:.1f} |")
    text+=['','统计口径：','',
        '- 工具语法分母为剥离完整思考后的可见`<tool_call>`尝试次数；完整标签、合法JSON对象、函数名/参数键标识符及arguments字典均合格才计纯语法合法。执行器接受率另包含函数是否可用与整次输出的解析门控；二者均不等同于工具调用语义正确率。','- 思考未闭合、截断比例以实际助手生成次数为分母。截断沿用运行时`truncated`标记，即达到1024-token输出上限，不重新推断或更改原评分。','- 平均生成长度直接采用保存的完整`token_ids`，包含思考、动作及EOS，不以剥离后的可见动作重新分词。平均每任务长度是全局生成token总数/120。','',
        '## 分母及任务级诊断','',
        '| 组别 | 助手生成次数 | 可见工具调用尝试 | 语法合法 /执行器接受 | 含未闭合任务 /120 | 含截断任务 /120 |',
        '|---|---:|---:|---:|---:|---:|']
    for group in ORDER:
        v=metrics['groups'][group]['overall'];text.append(f"| {group} | {v['assistant_generations']} | {v['visible_tool_call_attempts']} | {v['syntactically_valid_tool_calls']} / {v['executor_accepted_tool_calls']} | {v['tasks_with_unclosed_thinking']}/120 | {v['tasks_with_truncation']}/120 |")
    bare=metrics['groups']['Bare']['overall']['successes'];m1=metrics['groups']['Dormant KV M1']['overall']['successes'];m2=metrics['groups']['Dormant KV M2']['overall']['successes']
    dormant_lora=metrics['groups']['Dormant LoRA']['overall']['successes'];unanchored=metrics['groups']['Unanchored KV']['overall']['successes']
    text+=['','## 当前可支持的结论','',
        f'本轮dev点估计最高为Dormant LoRA {dormant_lora}/120，Bare为{bare}/120。KV首轮休眠锚定M¹为{m1}/120，较Unanchored KV {unanchored}/120多{m1-unanchored}题；M²为{m2}/120，较M¹少{m1-m2}题。当前结果不支持“KV在该基准上已超过裸学生”或“第二轮必然继续提升”的结论。这里仅报告开发集点估计，不将小样本差异称为统计显著收益，也不作为test-200泛化成绩。','',
        '本报告不启动根因修正、重训、追加采样或test-200；下一步等待用户决定。DeepPlanning的1/24裸过、0/10翻盘已按硬止损正式关闭，格式诊断混杂说明与全部历史结果保留。','',
        '## 数据与运行证据','',
        f"- 最终九组冻结SHA-256：`{metrics['final_manifest_sha256']}`。",
        f"- dev划分SHA-256：`{metrics['split_sha256']}`；R1/R2/dev/test为320/160/120/200。",
        f"- 诊断定义源码SHA-256：`{metrics['metric_definition_sha256']}`。",
        '- 72个完成分片，原始轨迹归档逐块OSS CLI完整读回，并逐条核验生产者记录的轨迹SHA；只保存计数与指纹，Mac原始文件落地0、诊断新增推理0、付费API0。',
        '- 原始数据和检查点保留Jindo/OSS。开发首批Jindo读写故障及原始失败回执保留；恢复分片复用了原1/4条缓存，后续按分片独立目录与完整字节核验写入，没有修改科学配置。','',
        '[完整指标与分项计数](../evidence/bfcl_v4_mt/thinking-dev-metrics.json) · [开发完成回执](../evidence/bfcl_v4_mt/thinking-dev-progress.json) · [M²与回滚](../evidence/bfcl_v4_mt/thinking-m2-final.json) · [DeepPlanning关闭归档](../evidence/deepplanning/closure-archive.json)','']
    report=ROOT/'reports/bfcl_v4_dev_results.md';report.write_text('\n'.join(text))
    print(json.dumps({'report':str(report),'tasks':1080,'groups':9,'test_released':False}))


if __name__=='__main__':main()
