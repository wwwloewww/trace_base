"""Frozen closure analysis with whole-cohort hardware provenance and matched references."""
import argparse,json,statistics
from pathlib import Path
import numpy as np
from dormant_kv.alfworld_env import TASK_FAMILIES
from summarize_alfworld_closure import behavior,paired,legacy,new_results,FAMILIES

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/alfworld/closure_cuda'
EV=ROOT/'evidence/alfworld/closure_multiseed_playbook'

def read(path):return json.loads(path.read_text())
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def cuda_rows(folder,cohort,expected):
    receipt=read(folder/'retrieval.json');assert receipt['exit_code']==0 and receipt['full_oss_readback_verified']
    output=folder/'retrieved/output';complete=read(output/'completed.json');assert complete['passed'] and complete['items']==92
    records={};devices=set()
    for file in output.glob('*.json'):
        row=read(file)
        if 'task_id' not in row:continue
        identifier=row['task_id'];assert identifier in expected and identifier not in records
        assert row['group']==cohort['group'] and row['split']==cohort['split']
        assert row['family']==expected[identifier] and row['seed']==101 and row['thinking'] is False
        assert type(row['success']) is bool and 0<len(row['turns'])<=50
        hw=row['hardware'];devices.add(hw['device'])
        assert hw['gpu_kind']=='H20-141GB' and hw['torch']=='2.6.0+cu124' and hw['transformers']=='5.2.0'
        assert hw['model_revision']=='b968826d9c46dd6066d109eabc6255188de91218'
        assert row['checkpoint_sha256']==(cohort['checkpoint']['sha256'] if cohort['checkpoint'] else None)
        assert row['playbook_sha256']==(cohort['playbook']['sha256'] if cohort['playbook'] else None)
        records[identifier]=row
    assert set(records)==set(expected) and len(devices)==1
    return records,{**receipt,'archive_object':read(folder/'plan.json')['archive_object'],'GPU_device':next(iter(devices))}

def paired_same_hardware(candidate,reference,ids,candidate_hardware,reference_hardware):
    if candidate_hardware!=reference_hardware:raise ValueError('Paired inference requires the same GPU hardware type')
    return paired(candidate,reference,ids)

def parity(new,old,ids):
    """Descriptive cross-hardware parity, never a same-hardware treatment effect."""
    mismatched_state=[];flips=[];actions_changed=[];text_changed=[];first_actions_changed=[];token_changed=[]
    shared_turns=shared_token_mismatches=0
    for identifier in ids:
        a,b=new[identifier],old[identifier]
        if a['turns'][0]['state']!=b['turns'][0]['state']:mismatched_state.append(identifier)
        if a['success']!=b['success']:flips.append(identifier)
        if a['turns'][0]['action']!=b['turns'][0]['action']:first_actions_changed.append(identifier)
        if [t['action'] for t in a['turns']]!=[t['action'] for t in b['turns']]:actions_changed.append(identifier)
        if [t.get('text') for t in a['turns']]!=[t.get('text') for t in b['turns']]:text_changed.append(identifier)
        if [t.get('token_ids') for t in a['turns']]!=[t.get('token_ids') for t in b['turns']]:token_changed.append(identifier)
        for left,right in zip(a['turns'],b['turns']):
            if left['state']!=right['state'] or left.get('prompt')!=right.get('prompt'):break
            if 'token_ids' in left and 'token_ids' in right:
                shared_turns+=1;shared_token_mismatches+=left['token_ids']!=right['token_ids']
    return {'n':len(ids),'initial_state_mismatches':mismatched_state,'success_flip_task_ids':flips,
        'action_sequence_changed_task_ids':actions_changed,'first_action_changed_task_ids':first_actions_changed,
        'generated_text_sequence_changed_task_ids':text_changed,'CUDA_successes':sum(new[i]['success'] for i in ids),
        'generated_token_sequence_changed_task_ids':token_changed,'same_state_token_compared_turns':shared_turns,
        'same_state_token_mismatched_turns':shared_token_mismatches,
        'MI308X_successes':sum(old[i]['success'] for i in ids),'interpretation':'cross-hardware reproducibility only; not a treatment comparison'}

def collect():
    protocol=read(RUN/'protocol.json');definitions=read(EV/'evaluation-cohorts.json');assets=read(EV/'checkpoint-assets.json')
    if (RUN/'generic-lora-asset.json').exists():
        for cohort in protocol['cohorts']:
            if cohort['group']=='generic-lora':cohort['checkpoint']=read(RUN/'generic-lora-asset.json')
    groups={};hardware={};archives=[];pending=[]
    plans={}
    for file in (RUN/'jobs').glob('*/plan.json'):
        plan=read(file)
        if plan['id'].startswith('eval-'):
            identity=plan['id'][5:];assert identity not in plans;plans[identity]=file.parent
    for split,definition in definitions.items():
        expected={i:TASK_FAMILIES[i.split('-',1)[0]] for i in definition['task_ids']}
        old=legacy(split,expected)
        groups[split]={('bare' if name=='bare' else name+'-s17'):rows for name,rows in old.items()}
        hardware[split]={name:'MI308X' for name in groups[split]}
        for cohort in [c for c in protocol['cohorts'] if c['split']==split]:
            name=cohort['group']
            if cohort['reuse_complete_mi308x']:
                rows,index=new_results(name,split,expected,assets);archives.extend(index)
            else:
                folder=plans.get(cohort['id'])
                if folder is None or not (folder/'retrieval.json').exists():pending.append(cohort['id']);continue
                rows,index=cuda_rows(folder,cohort,expected);archives.append(index)
            groups[split][name]=rows;hardware[split][name]=cohort['hardware']
    return protocol,definitions,groups,hardware,archives,pending

def metrics_for(groups,definitions):
    result={}
    for split,entries in groups.items():
        ids=definitions[split]['task_ids'];expected={i:TASK_FAMILIES[i.split('-',1)[0]] for i in ids}
        result[split]={name:{'overall':behavior(list(rows.values())),
            'families':{f:behavior([rows[i] for i in ids if expected[i]==f]) for f in FAMILIES}} for name,rows in entries.items()}
    return result

def stability_table(metrics):
    result={}
    for split,groups in metrics.items():
        result[split]={}
        for method in ('unanchored','m1','m2','lora'):
            result[split][method]={}
            for family in ('overall',*FAMILIES):
                rows=[groups[f'{method}-s{s}']['overall'] if family=='overall' else groups[f'{method}-s{s}']['families'][family] for s in (17,18,19)]
                result[split][method][family]={key:{'values':[r[key] for r in rows],
                    'mean':float(np.mean([r[key] for r in rows])),'std_sample':float(np.std([r[key] for r in rows],ddof=1))}
                    for key in ('success_rate','legal_rate','go_share','alternating_go_ge6')}
    return result

def comparisons_for(groups,hardware,definitions):
    result={}
    for split,entries in groups.items():
        result[split]=[];ids=definitions[split]['task_ids']
        candidates=['playbook-compact','playbook-family','offline-sft-kv','offline-sft-lora']
        if split=='valid_seen':candidates+=['same-state-kv','same-state-lora','generic-kv','generic-lora']
        for candidate in candidates:
            refs=['bare','m1','m2','lora']
            for ref in refs:
                reference=('reference-'+ref) if hardware[split][candidate]=='H20-141GB' else ('bare' if ref=='bare' else ref+'-s17')
                row=paired_same_hardware(entries[candidate],entries[reference],ids,hardware[split][candidate],hardware[split][reference])
                result[split].append({'candidate':candidate,'reference':reference,'hardware':hardware[split][candidate],**row})
    return result

def parallelism_for(groups,hardware):
    completed={}
    for file in (RUN/'jobs').glob('*/plan.json'):
        plan=read(file)
        if plan['id'].startswith('eval-'):
            out=file.parent/'retrieved/output/completed.json'
            if out.exists():completed[plan['id'][5:]]=read(out).get('resident_replicas',1)
    return {s:{g:(1 if hardware[s][g]=='MI308X' else completed[g+'-'+('seen' if s=='valid_seen' else 'unseen')]) for g in entries} for s,entries in groups.items()}

def generic_training_summary():
    output=RUN/'jobs/slot01-generic-lora-train-v1/retrieved/output';config=read(output/'training.json')
    assert config['seed']==17 and config['updates']==46 and config['learning_rate']==1e-4
    assert config['logical_world_size']==8 and config['ema_alpha']==0 and config['teacher']=='frozen_bare'
    steps=[json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
    assert [r['step'] for r in steps]==list(range(1,47))
    draws=[]
    for rank in range(8):
        records=[json.loads(line) for line in (output/f'draws-logical-rank-{rank:02d}.jsonl').read_text().splitlines()]
        assert len(records)==46 and all(r['rank']==rank and r['seed']==17+r['step']*8+rank for r in records)
        assert all(r['stream']==('wake' if rank<4 else 'control') for r in records);draws.extend(records)
    assert all(np.isfinite(r[k]) for r in steps for k in ('loss','loss_wake','loss_control','gradient_norm','lr'))
    return {'config':config,'rank':16,'alpha':32,'completed_updates':46,'wake_exposures':184,'generic_exposures':184,
        'distinct_wake_rows':len({r['row_index'] for r in draws if r['stream']=='wake'}),
        'distinct_generic_rows':len({r['row_index'] for r in draws if r['stream']=='control'}),
        'wake_parse_valid_rate':sum(r['valid'] for r in draws if r['stream']=='wake')/184,
        'generic_nonempty_completion_rate':sum(r['valid'] for r in draws if r['stream']=='control')/184,
        'last_four_wake_loss':statistics.mean(r['loss_wake'] for r in steps[-4:]),
        'last_four_generic_loss':statistics.mean(r['loss_control'] for r in steps[-4:]),
        'preclip_gradient_peak':max(r['gradient_norm'] for r in steps),'all_numeric_finite':True,
        'checkpoint':read(RUN/'generic-lora-asset.json')}

def render(output,bench,metadata,protocol):
    metrics=output['metrics'];stability=output['stability'];hardware=output['hardware_by_cohort']
    lines=['# ALFWorld 收口：多种子、Playbook、训练支集与部署开销','',
        '所有固定配方评测完成。本轮零新增超参搜索、零按开发集选点、零付费模型 API。已完成的训练全部复用；迁移后仅补齐 Generic LoRA。WebShop test-500 与 18 配置部署压测直接复用已封存结果，未重跑。','',
        '## 主要结果','',
        '三种子汇总中，M²的成功率点估计最高：seen为45.29% ± 7.63%，unseen为50.00% ± 5.43%；Dormant LoRA分别为34.78% ± 8.63%、44.57% ± 8.63%。这些为3个固定最终检查点的均值与样本标准差，含下述分硬件复用边界，不能把单一seed17的结果当作跨种子稳定上限。',
        'H20同卡对照中，Same-State KV/LoRA为27/92、33/92，Generic KV/LoRA为18/92、0/92，对应Dormant参照为39/92、41/92。仅用同一触发状态或通用提示替代成功延续支集，未恢复到本轮Dormant参照的点估计水平；Generic LoRA的训练平台差异另见下文。低训练KL也未保证完整交互成功。',
        'Offline SFT KV的seen/unseen为31/92、36/92，LoRA为33/92、41/92。Playbook-Compact为30/92（MI308X seen）与31/92（H20 unseen），Family为26/92与26/92。完整同硬件配对胜负、CI与p值见后表；不据此追加调参或选点。','',
        '## CUDA 迁移与统计边界','',
        '新作业在灵境 H20-141GB（实际设备 NVIDIA H20-3e）执行，PyTorch 2.6.0+cu124、Transformers 5.2.0、原生 CUDA SDPA。固定底座 revision `b968826d9c46dd6066d109eabc6255188de91218`；评测 seed 101、no-think 贪婪、96 tokens、50 步。seen/unseen 各 92 局。',
        '9 个已在 MI308X 完整回收的 92 局队列直接复用；27 个队列在 H20 整组执行（2,484 局）。旧 MI308X 未完成队列的 180 局只保留归档，不混入替代队列。1D/1E 与同型 H20 上重跑的 Bare、M¹、M²-54、Dormant LoRA 配对。',
        '跨硬件数值漂移单独描述，不作为方法收益。三种子统计按固定检查点汇总，逐项标注硬件；若硬件与种子相关，不能将其差异全部归因于训练随机性。MI308X 未锚定对照只作历史描述，不与 H20 新对照作配对显著性检验。',
        'Generic LoRA 固定 46 步、r=16、alpha=32、lr=1e-4、seed 17；单张 H20 顺序累积 8 个逻辑 rank（4 wake + 4 generic），按原 rank 种子独立采样，梯度总和除以 8 后统一裁剪、更新；未改变全局 batch 或样本暴露量。',
        '训练平台也须区分：仅原先未完成的 Generic LoRA 在 CUDA 补训，其余检查点复用 MI308X 训练产物。因此所有新对照的推理硬件已匹配，但 Generic LoRA 的训练运行栈未与其余组统一；其差异不能全部归因于支集类型。跨平台推理核对同时包含硬件及 PyTorch/ROCm/CUDA 运行栈变化。',
        'Retail 独立测试保持封存。unseen 是用户预先授权的固定配方复测，未用于调参。','',
        '## 1B 三种子稳定性','','固定最终 Step 46 / 54；以下均为百分点的均值 ± 样本标准差（ddof=1）。','',
        '| 分区 | 方法 | seed17/18/19 成功局数 | 硬件17/18/19 | 总体 | Clean | Heat | Cool | PickTwo |',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    for split,methods in stability.items():
        for method,entry in methods.items():
            counts='/'.join(str(metrics[split][f'{method}-s{s}']['overall']['successes']) for s in (17,18,19))
            devices='/'.join(hardware[split][f'{method}-s{s}'] for s in (17,18,19))
            cells=[f"{entry[f]['success_rate']['mean']*100:.2f} ± {entry[f]['success_rate']['std_sample']*100:.2f}" for f in ('overall',*FAMILIES)]
            lines.append('| '+split+' | '+method+' | '+counts+' | '+devices+' | '+' | '.join(cells)+' |')
    lines+=['','### 行为稳定性','','| 分区 | 方法 | 任务族 | 合法率 mean ± std (%) | go 占比 mean ± std (%) | 往返局数 mean ± std |','|---|---|---|---:|---:|---:|']
    for split,methods in stability.items():
        for method,entry in methods.items():
            for family,m in entry.items():
                cells=[f"{m[k]['mean']*scale:.2f} ± {m[k]['std_sample']*scale:.2f}" for k,scale in [('legal_rate',100),('go_share',100),('alternating_go_ge6',1)]]
                lines.append('| '+split+' | '+method+' | '+family+' | '+' | '.join(cells)+' |')
    lines+=['','## 1C/1D/1E 固定对照','','Playbook 由 182 条 train 翻盘经验一次离线生成。Compact 12 条、405 tokens；Family 四族 28 条加同批通用检查、1,213 tokens，补长仅复用同次生成内容。无二次生成或评测反馈。',
        'Offline SFT 在相同 wake/dorm 池上对动作及 EOS 做 CE。Same-State 将裸教师锚点移到同一触发状态；Generic 用 182 条固定非 ALFWorld 指令替代成功延续锚点。固定 46 步、4+4、seed17。输入增量在各方法实际经过的相同状态逐步与裸提示对照计数。',
        '轨迹延迟为实际单步生成中位数；部分队列单卡1个模型进程、后续队列单卡2个独立进程并行，且实际状态长度不同，因此这些秒数只描述运行成本，不作为提示开销的因果比较。Playbook 的受控延迟/显存开销采用1F已归档的同MI308X、同K、固定输入/输出长度微基准。','',
        '| 分区 | 方法 | GPU | 每卡进程 | 成功/92 | 合法率 | go 占比 | 往返局数 | 输入增量 tok/步 | 生成秒/步 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split,entries in metrics.items():
        names=['bare','unanchored-s17','unanchored-lora-s17','m1-s17','m2-s17','lora-s17']
        names+=['reference-'+n for n in ('bare','m1','m2','lora')]
        names+=['playbook-compact','playbook-family','offline-sft-kv','offline-sft-lora']
        if split=='valid_seen':names+=['same-state-kv','same-state-lora','generic-kv','generic-lora']
        for name in names:
            m=entries[name]['overall'];lines.append(f"| {split} | {name} | {hardware[split][name]} | {output['model_processes_per_GPU'][split][name]} | {m['successes']} | {m['legal_rate']:.2%} | {m['go_share']:.2%} | {m['alternating_go_ge6']} | {m['mean_input_token_delta']:.1f} | {m['median_turn_seconds']:.4f} |")
    lines+=['','### 同硬件配对统计','','精确双侧 McNemar；任务级配对 Bootstrap 20,000 次、seed17。p 值未经多重比较校正，作为预设收口对照报告，不根据结果追加搜索。','',
        '| 分区 | 候选 − 参照 | GPU | 胜/负 | 差 pp [95% CI] | p |','|---|---|---|---:|---:|---:|']
    for split,rows in output['paired_tests'].items():
        for r in rows:
            ci=r['ci95'];lines.append(f"| {split} | {r['candidate']} − {r['reference']} | {r['hardware']} | {r['wins']}/{r['losses']} | {r['success_difference']*100:.2f} [{ci[0]*100:.2f}, {ci[1]*100:.2f}] | {r['mcnemar_exact_two_sided_p']:.5g} |")
    lines+=['','## MI308X 与 CUDA 推理一致性','','相同固定检查点与任务，分别完整运行；这里只衡量硬件迁移的可复现程度。','',
        '| 分区 | 固定参照 | MI308X成功 | H20成功 | 成功翻转 | 首动作变化 | 整段动作变化 | 初始状态变化 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for split,rows in output['cross_hardware_parity'].items():
        for name,r in rows.items():lines.append(f"| {split} | {name} | {r['MI308X_successes']} | {r['CUDA_successes']} | {len(r['success_flip_task_ids'])} | {len(r['first_action_changed_task_ids'])} | {len(r['action_sequence_changed_task_ids'])} | {len(r['initial_state_mismatches'])} |")
    lines+=['','## 1F 已归档单卡多技能部署压测','','复用 MI308X 的 18 配置，不重跑。由冻结权重派生独立参数实例，仅证明系统开销，不声称学会 32 个新技能。LoRA grouped 为逐请求不同权重的两次 batched GEMM；merged-upper 是共享单适配器的理想上界，不支持异构实例。',
        '基础输入 512 tokens、固定生成 64 tokens，3 轮预热、10 轮测量；GPU 同步计时。Prefill 包含前缀缓存构建，decode 统计后续 63 步。下列 IQR 为 [Q25,Q75]；原始十次测量保留在 deployment-results.json。','',
        '| 方法 | K | 输入tokens | 峰值GB median [IQR] | Prefill ms median [IQR] | Decode tok/s median [IQR] | 总延迟额外开销 |','|---|---:|---:|---|---|---|---:|']
    for r in bench:
        s=r['summary'];cells=[f"{s[k]['median']:.3f} [{s[k]['q25']:.3f}, {s[k]['q75']:.3f}]" for k in ('peak_allocated_GB','prefill_ms','decode_tokens_per_second')]
        lines.append(f"| {r['method']} | {r['K']} | {r['actual_input_tokens']} | "+' | '.join(cells)+f" | {r['relative_to_bare']['end_to_end_ms']:.2%} |")
    lines+=['','| 方法 | K | Prefill额外开销 | 显存额外开销 | Decode/Bare |','|---|---:|---:|---:|---:|']
    for r in bench:lines.append(f"| {r['method']} | {r['K']} | {r['relative_to_bare']['prefill_ms']:.2%} | {r['relative_to_bare']['peak_allocated_GB']:.2%} | {r['decode_throughput_ratio']:.3f} |")
    lines+=['','单模块磁盘大小 MB：`'+json.dumps(metadata['single_skill_disk_MB'])+'`。',
        '单模块运行时参数 MB：`'+json.dumps(metadata['single_skill_runtime_MB'])+'`。文本无可训练参数，KV 缓存计入峰值。','',
        '## 证据与归档','','结果、分硬件队列索引、逐任务成功与跨卡差异见同名 evidence 目录。原始日志、完整轨迹、冻结源码及权重保留在私有 OSS，以生产端 SHA-256 和完整回读校验关联。基础设施失败不计作任务失败；历史档案保持只读。ALFWorld 阶段正式封口，不启动后续实验。','']
    return '\n'.join(lines)

def main():
    p=argparse.ArgumentParser();p.add_argument('--progress',action='store_true');a=p.parse_args()
    protocol,definitions,groups,hardware,archives,pending=collect()
    if pending:
        if not a.progress:raise RuntimeError(f'{len(pending)} whole CUDA cohorts remain incomplete')
        progress={'complete':False,'pending':pending,'completed_cohorts':{s:{n:{'hardware':hardware[s][n],'successes':sum(r['success'] for r in rows.values()),'episodes':len(rows)} for n,rows in entries.items()} for s,entries in groups.items()}}
        write(RUN/'analysis-progress.json',progress);print(json.dumps({'pending':len(pending),'completed_new_CUDA':27-len(pending)}));return
    metrics=metrics_for(groups,definitions);stability=stability_table(metrics);comparisons=comparisons_for(groups,hardware,definitions)
    training=generic_training_summary();write(EV/'generic-lora-training.json',training)
    assets=read(EV/'checkpoint-assets.json');assets['generic-lora']=training['checkpoint'];write(EV/'checkpoint-assets.json',assets)
    cross={s:{name:parity(entries['reference-'+name],entries['bare' if name=='bare' else name+'-s17'],definitions[s]['task_ids']) for name in ('bare','m1','m2','lora')} for s,entries in groups.items()}
    deployment=ROOT/'runs/alfworld/closure_multiseed_playbook/deployment/a00/retrieved/output/smoke'
    metadata=read(deployment/'completed.json');bench=read(deployment/'results.json')
    assert metadata['passed'] and len(bench)==18 and all(len(r['measurements'])==10 for r in bench)
    for seed in (18,19):assert read(EV/f'rollback-s{seed}.json')['exception_elements']==0
    output={'complete':True,'seed_order':[17,18,19],'std_definition':'sample std, ddof=1, across three fixed training seeds; heterogeneous evaluation hardware explicitly disclosed',
        'metrics':metrics,'stability':stability,'paired_tests':comparisons,'hardware_by_cohort':hardware,'cross_hardware_parity':cross,
        'model_processes_per_GPU':parallelism_for(groups,hardware),
        'generic_lora_training':training,
        'deployment':metadata,'bootstrap_draws':20000,'bootstrap_seed':17,'external_api_calls':0,'hyperparameter_search':False,
        'CUDA_episodes':2484,'reused_MI308X_whole_cohorts':9,'excluded_partial_MI308X_episodes':180,
        'multiple_testing':'unadjusted exploratory fixed closure comparisons','test_role':'authorized fixed-checkpoint replication; no tuning or selection'}
    write(EV/'results.json',output);write(EV/'evaluation-archive-index.json',archives);write(EV/'deployment-results.json',bench)
    write(EV/'per-task-success.json',{s:{g:[{'task_id':i,'success':rows[i]['success']} for i in definitions[s]['task_ids']] for g,rows in entries.items()} for s,entries in groups.items()})
    write(EV/'CUDA-cohort-provenance.json',{'hardware_by_cohort':hardware,'model_processes_per_GPU':output['model_processes_per_GPU'],'protocol_sha256':__import__('hashlib').sha256((RUN/'protocol.json').read_bytes()).hexdigest(),
        'whole_92_only':True,'CUDA_episodes':2484,'reused_MI308X_whole_cohorts':9,'partial_MI308X_episodes_excluded':180})
    write(EV/'CUDA-execution-status.json',{**read(RUN/'execution-status.json'),'scientific_evaluation_complete':True,
        'old_MI308X_pause_records':'historical Dec 6 records retained unchanged; do not resume the old MI308X queue'})
    (ROOT/'reports/alfworld_closure_multiseed_playbook_results.md').write_text(render(output,bench,metadata,protocol))
    print(json.dumps({s:{n:m['overall']['successes'] for n,m in entries.items()} for s,entries in metrics.items()}))

if __name__=='__main__':main()
