"""Final fixed-checkpoint closure analysis; no checkpoint or prompt selection."""
from collections import Counter
from itertools import groupby
import json,statistics
from pathlib import Path
import numpy as np
from summarize_alfworld_checkpoint import read_results
from summarize_alfworld_baseline import group_metrics
from summarize_webshop_w2 import exact_mcnemar,bootstrap_ci
from dormant_kv.alfworld_env import TASK_FAMILIES

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/alfworld/closure_multiseed_playbook';EV=ROOT/'evidence/alfworld/closure_multiseed_playbook'
FAMILIES=('Clean','Heat','Cool','PickTwo')

def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def behavior(rows):
    m=group_metrics(rows);verbs=Counter();alternating=same=consecutive=0
    for row in rows:
        actions=[t['action'] or '' for t in row['turns']];words=[a.split()[0] if a else '(none)' for a in actions];verbs.update(words)
        same+=any(a.startswith('go ') and sum(1 for _ in r)>=3 for a,r in groupby(actions))
        consecutive+=any(v=='go' and sum(1 for _ in r)>=5 for v,r in groupby(words))
        alternating+=any(a.startswith('go to ') and b.startswith('go to ') and a!=b and actions[i:i+6]==[a,b]*3 for i,(a,b) in enumerate(zip(actions,actions[1:])))
    turns=[t for r in rows for t in r['turns']]
    m.update(success_rate=m['successes']/len(rows),legal_rate=m['valid_actions']/m['turns'],go_share=verbs['go']/m['turns'],
        first_verbs=dict(verbs),alternating_go_ge6=alternating,same_go_ge3=same,consecutive_go_ge5=consecutive,
        median_turn_seconds=statistics.median(t['seconds'] for t in turns),
        mean_input_token_delta=statistics.mean(t.get('input_token_delta',0) for t in turns))
    return m

def paired(a,b,ids):
    delta=np.array([int(a[i]['success'])-int(b[i]['success']) for i in ids],dtype=float)
    wins=int((delta>0).sum());losses=int((delta<0).sum())
    assert all(a[i]['turns'][0]['state']==b[i]['turns'][0]['state'] for i in ids)
    return {'n':len(ids),'wins':wins,'losses':losses,'success_difference':float(delta.mean()),
        'ci95':bootstrap_ci(delta),'mcnemar_exact_two_sided_p':exact_mcnemar(wins,losses)}

def legacy(split,expected):
    if split=='valid_seen':
        paths={'bare':'bare-gate1-v1','unanchored':'stage3d_anchor_ablation/eval-kv','m1':'stage3b/eval-kv',
            'm2':'stage3d3_m2_54step/eval-m2','lora':'stage3b/eval-lora',
            'unanchored-lora':'stage3d4_lora_anchor_ablation/eval-valid_seen'}
    else:
        paths={name:'valid_unseen_blind_eval/eval-'+name for name in ('bare','unanchored','m1','m2','lora')}
        paths['unanchored-lora']='stage3d4_lora_anchor_ablation/eval-valid_unseen'
    result={}
    for name,path in paths.items():
        key='lora_sha256' if name in ('bare','lora','unanchored-lora') else 'kv_sha256'
        rows,identity=read_results(ROOT/'runs/alfworld'/path,expected,adapter_key=key,split=split)
        assert identity[0]=='b968826d9c46dd6066d109eabc6255188de91218' and identity[2]==101
        result[name]=rows
    return result

def new_results(group,split,expected,assets):
    records={};archives=[]
    for planfile in sorted((RUN/'eval'/group/split).glob('s*/plan.json')):
        folder=planfile.parent
        if not (folder/'retrieval.json').exists():continue
        plan=read(planfile);receipt=read(folder/'retrieval.json');assert receipt['full_oss_readback_verified']
        out=folder/'retrieved/output/smoke';rows=[]
        for file in out.glob('rank-*/*.json'):
            row=read(file)
            if 'task_id' in row:rows.append(row)
        if receipt['worker_exit']:
            assert not rows,'Partial failure needs an explicit missing-ID-only recovery'
            continue
        assert read(out/'completed.json')['passed']
        assert set(r['task_id'] for r in rows)==set(plan['items'])
        runtimes=[read(p) for p in out.glob('rank-*/runtime.json')];assert len(runtimes)==plan['gpus']
        assert all('MI308X' in r['device'] and r['transformers']=='5.2.0' for r in runtimes)
        for row in rows:
            identifier=row['task_id'];assert identifier in expected and identifier not in records
            assert row['split']==split and row['group']==group and not row['thinking'] and row['seed']==101
            assert type(row['success']) is bool and row['family']==expected[identifier] and len(row['turns'])<=50
            if group.startswith('playbook-'):assert row['playbook_sha256']==assets[group]['sha256']
            else:assert row['checkpoint_sha256']==assets[group]['sha256']
            records[identifier]=row
        archives.append({**receipt,'result_object':plan['result_object']})
    assert set(records)==set(expected),(group,split,len(records),'Incomplete fixed cohort')
    return records,archives

def main():
    protocol=read(EV/'evaluation-cohorts.json');assets=read(EV/'checkpoint-assets.json');cohorts={};summaries={};archives=[]
    for split,definition in protocol.items():
        ids=definition['task_ids'];expected={i:TASK_FAMILIES[i.split('-',1)[0]] for i in ids}
        old=legacy(split,expected);groups={f'{name}-s17':rows for name,rows in old.items() if name!='bare'};groups['bare']=old['bare']
        requested=[f'{method}-s{seed}' for seed in (18,19) for method in ('unanchored','m1','m2','lora')]
        requested+=['playbook-compact','playbook-family','offline-sft-kv','offline-sft-lora']
        if split=='valid_seen':requested +=['same-state-kv','same-state-lora','generic-kv','generic-lora']
        for group in requested:
            rows,index=new_results(group,split,expected,assets);groups[group]=rows;archives.extend(index)
        for name,rows in groups.items():
            assert all(rows[i]['turns'][0]['state']==old['bare'][i]['turns'][0]['state'] for i in ids)
        cohorts[split]=groups
        summaries[split]={name:{'overall':behavior(list(rows.values())),
            'families':{f:behavior([rows[i] for i in ids if expected[i]==f]) for f in FAMILIES}} for name,rows in groups.items()}
    stability={}
    for split,groups in summaries.items():
        stability[split]={}
        for method in ('unanchored','m1','m2','lora'):
            entry={}
            for family in ('overall',*FAMILIES):
                rows=[groups[f'{method}-s{s}']['overall' if family=='overall' else 'families'] for s in (17,18,19)]
                if family!='overall':rows=[r[family] for r in rows]
                entry[family]={key:{'values':[r[key] for r in rows],'mean':float(np.mean([r[key] for r in rows])),
                    'std_sample':float(np.std([r[key] for r in rows],ddof=1))} for key in
                    ('success_rate','legal_rate','go_share','alternating_go_ge6')}
            stability[split][method]=entry
    comparisons={}
    for split,groups in cohorts.items():
        ids=protocol[split]['task_ids'];pairs=[]
        for book in ('playbook-compact','playbook-family'):
            pairs.extend((book,ref) for ref in ('bare','m1-s17','m2-s17','lora-s17'))
        for group in ('offline-sft-kv','offline-sft-lora'):
            pairs.extend((group,ref) for ref in ('m1-s17','m2-s17','lora-s17','unanchored-s17','unanchored-lora-s17'))
        if split=='valid_seen':
            for carrier in ('kv','lora'):
                for objective in ('same-state','generic'):
                    pairs.extend((f'{objective}-{carrier}',ref) for ref in
                        (('unanchored-s17','m1-s17') if carrier=='kv' else ('unanchored-lora-s17','lora-s17')))
        comparisons[split]=[{'candidate':a,'reference':b,**paired(groups[a],groups[b],ids)} for a,b in pairs]
    deployment=RUN/'deployment/a00/retrieved/output/smoke'
    metadata=read(deployment/'completed.json');assert metadata['passed']
    bench=read(deployment/'results.json');assert len(bench)==18 and all(len(r['measurements'])==10 for r in bench)
    for seed in (18,19):assert read(EV/f'rollback-s{seed}.json')['exception_elements']==0
    output={'seed_order':[17,18,19],'std_definition':'sample standard deviation, ddof=1, across three training seeds',
        'metrics':summaries,'stability':stability,'paired_tests':comparisons,'deployment':metadata,
        'bootstrap_draws':20000,'bootstrap_seed':17,'external_api_calls':0,'hyperparameter_search':False,
        'test_role':'valid_unseen is a preauthorized fixed-checkpoint replication; no tuning or selection',
        'multiple_testing':'ALFWorld p-values are unadjusted exploratory closure comparisons; no new significance claim from a search',
        'complete':True}
    write(EV/'results.json',output);write(EV/'evaluation-archive-index.json',archives);write(EV/'deployment-results.json',bench)
    write(EV/'per-task-success.json',{split:{g:[{'task_id':i,'success':rows[i]['success']} for i in protocol[split]['task_ids']] for g,rows in groups.items()} for split,groups in cohorts.items()})
    lines=['# ALFWorld 收口：三种子、Text Playbook、离线 SFT、支集消融与部署压测','',
        '本轮零新增超参探索、零开发集选点、零外部模型 API。训练复测复用 seed 17 的归档源码和配方，仅更换训练随机种子；M² 使用各自同种子的 M¹，两个回滚校验均满足 exception_elements = 0。所有新评测固定 MI308X、seed 101、no-think 贪婪、96 tokens、50 步。',
        '', 'valid_seen 与 valid_unseen 各 92 局；unseen 任务清单 SHA-256 为 `77896e7c57386a18e65a6716824c9a5f738d01c4a87bac15ab5c87a35492675c`。本轮 unseen 是预先授权的固定检查点复测，未用于调参。Retail 独立测试未读取。',
        '', '## 三种子稳定性','', '均值与样本标准差以百分点表示；保留固定最终步 46 / 54，不选择中间检查点。','',
        '| 分区 | 方法 | seed 17/18/19 成功局数 | 总体 mean ± std | Clean | Heat | Cool | PickTwo |','|---|---|---|---:|---:|---:|---:|---:|']
    for split,methods in stability.items():
        for method,entry in methods.items():
            counts='/'.join(str(summaries[split][f'{method}-s{s}']['overall']['successes']) for s in (17,18,19))
            cells=[f"{entry[f]['success_rate']['mean']*100:.2f} ± {entry[f]['success_rate']['std_sample']*100:.2f}" for f in ('overall',*FAMILIES)]
            lines.append('| '+split+' | '+method+' | '+counts+' | '+' | '.join(cells)+' |')
    lines+=['','### 三种子行为稳定性','','| 分区 | 方法 | 任务族 | 合法率 mean ± std (%) | go 占比 mean ± std (%) | 往返局数 mean ± std |','|---|---|---|---:|---:|---:|']
    for split,methods in stability.items():
        for method,entry in methods.items():
            for family,m in entry.items():
                values=[f"{m[k]['mean']*scale:.2f} ± {m[k]['std_sample']*scale:.2f}" for k,scale in [('legal_rate',100),('go_share',100),('alternating_go_ge6',1)]]
                lines.append('| '+split+' | '+method+' | '+family+' | '+' | '.join(values)+' |')
    lines+=['','## 固定基线与新增对照','','Playbook 仅由 182 条 Round-1 train 翻盘样本一次离线提炼，Compact 12 条规则、405 tokens；Family 四族 28 条规则加同批生成的通用检查、1,213 tokens。Family 原文不足长度，通过复用同次生成内容完成格式修复，未再次生成、未读取验证反馈。',
        '', 'Offline SFT 使用相同 wake/dorm 池的动作标签与 EOS 做 completion CE；Same-State 仅在同一触发状态上分别使用特权/裸教师；Generic 使用 182 条固定非 ALFWorld 通用指令，未用轨迹延续锚点。六组均固定 46 步、4+4、seed 17。','',
        '| 分区 | 方法 | 成功/92 | 合法率 | go 占比 | 往返循环局数 | 输入增量 tok/步 | 中位生成秒/步 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for split,groups in summaries.items():
        names=['bare','unanchored-s17','unanchored-lora-s17','m1-s17','m2-s17','lora-s17','playbook-compact','playbook-family','offline-sft-kv','offline-sft-lora']
        if split=='valid_seen':names+=['same-state-kv','same-state-lora','generic-kv','generic-lora']
        for name in names:
            m=groups[name]['overall'];lines.append(f"| {split} | {name} | {m['successes']} | {m['legal_rate']:.2%} | {m['go_share']:.2%} | {m['alternating_go_ge6']} | {m['mean_input_token_delta']:.1f} | {m['median_turn_seconds']:.4f} |")
    lines+=['','## 配对比较','','两侧精确 McNemar，任务级配对 Bootstrap 20,000 次、seed 17。下表 p 值未经多重比较校正，解释为预设收口对照，不根据结果追加搜索。','',
        '| 分区 | 候选 − 参照 | 胜/负 | 成功率差 pp [95% CI] | McNemar p |','|---|---|---:|---:|---:|']
    for split,rows in comparisons.items():
        for r in rows:
            ci=r['ci95'];lines.append(f"| {split} | {r['candidate']} − {r['reference']} | {r['wins']}/{r['losses']} | {r['success_difference']*100:.2f} [{ci[0]*100:.2f}, {ci[1]*100:.2f}] | {r['mcnemar_exact_two_sided_p']:.5g} |")
    lines+=['','## 单卡部署压测','','采用用户确认的独立参数实例系统压测：参数银行来自冻结模块的确定性不同实例，不声称训练了 32 个新技能。LoRA grouped 为真实同批不同权重的两次 batched GEMM；merged-upper 为所有请求共享单适配器的理想参考，不具备异构服务能力。Text 的实例标签不同，规则正文来自冻结 Playbook。',
        '', '每个请求基础输入 512 tokens、固定生成 64 tokens；3 轮预热、10 轮测量。Prefill 含 prefix cache 构建；decode 吞吐分母为后续 63 次解码耗时。所有计时均同步 GPU，IQR 原始数据见轻量 JSON。','',
        '| 方法 | K | 输入 tokens | 峰值显存 GB | Prefill ms median [Q25, Q75] | Decode tok/s median [Q25, Q75] | 总延迟额外开销 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in bench:
        s=r['summary'];p=s['prefill_ms'];d=s['decode_tokens_per_second'];lines.append(f"| {r['method']} | {r['K']} | {r['actual_input_tokens']} | {s['peak_allocated_GB']['median']:.3f} | {p['median']:.2f} [{p['q25']:.2f}, {p['q75']:.2f}] | {d['median']:.2f} [{d['q25']:.2f}, {d['q75']:.2f}] | {r['relative_to_bare']['end_to_end_ms']:.2%} |")
    lines+=['','| 方法 | K | Prefill 额外开销 | 峰值显存额外开销 | Decode 吞吐 / Bare |','|---|---:|---:|---:|---:|']
    for r in bench:lines.append(f"| {r['method']} | {r['K']} | {r['relative_to_bare']['prefill_ms']:.2%} | {r['relative_to_bare']['peak_allocated_GB']:.2%} | {r['decode_throughput_ratio']:.3f} |")
    lines+=['','单模块磁盘大小 MB：`'+json.dumps(metadata['single_skill_disk_MB'],ensure_ascii=False)+'`。',
        '单模块运行时参数大小 MB：`'+json.dumps(metadata['single_skill_runtime_MB'],ensure_ascii=False)+'`。文本没有可训练参数，其 token KV 占用已计入峰值显存。',
        '', '原始输出、权重和日志均在私有 OSS，并执行完整回读 SHA-256 校验。失败的打包尝试保留，零局失败尝试不计为模型任务失败；已修复缺失 LoRA 依赖与旧 split 入口。历史归档未修改。','']
    (ROOT/'reports/alfworld_closure_multiseed_playbook_results.md').write_text('\n'.join(lines))
    print(json.dumps({split:{name:m['overall']['successes'] for name,m in groups.items()} for split,groups in summaries.items()}))

if __name__=='__main__':main()
