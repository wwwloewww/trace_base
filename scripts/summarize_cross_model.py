"""One final analysis of fixed six-group cohorts; never drives scheduling."""
from collections import Counter
from itertools import groupby
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
RUN=ROOT/'runs/alfworld/cross_model';EV=ROOT/'evidence/alfworld/cross_model'
GROUPS=('bare','unanchored-kv','m1','m2','unanchored-lora','dormant-lora')
PAIRS=(('m1','unanchored-kv'),('dormant-lora','unanchored-lora'),('m1','bare'),('m2','bare'),('m2','m1'),('m1','dormant-lora'),('m2','dormant-lora'))
FAMILIES=('Clean','Heat','Cool','PickTwo')

def read(path):return json.loads(path.read_text())
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def metrics(rows):
    assert rows
    verbs=Counter();turns=[];consecutive=alternating=0
    for row in rows:
        actions=[t['action'] or '' for t in row['turns']];words=[a.split()[0] if a else '(none)' for a in actions];verbs.update(words);turns.extend(row['turns'])
        consecutive+=int(any(v=='go' and sum(1 for _ in run)>=5 for v,run in groupby(words)))
        alternating+=int(any(a.startswith('go to ') and b.startswith('go to ') and a!=b and actions[i:i+6]==[a,b]*3 for i,(a,b) in enumerate(zip(actions,actions[1:]))))
    n=len(turns)
    return {'episodes':len(rows),'successes':sum(r['success'] for r in rows),'success_rate':sum(r['success'] for r in rows)/len(rows),
        'turns':n,'valid_actions':sum(bool(t['admissible']) for t in turns),'legal_action_rate':sum(bool(t['admissible']) for t in turns)/n if n else 0.,
        'go_share':verbs['go']/n if n else 0.,'first_verbs':dict(verbs),'interaction_counts':{v:verbs[v] for v in ('take','put','cool','heat')},
        'consecutive_go_ge5':consecutive,'alternating_go_ge6':alternating}

def paired(candidate,reference,ids):
    delta=np.array([int(candidate[i]['success'])-int(reference[i]['success']) for i in ids],dtype=float)
    assert all(candidate[i]['turns'][0]['state']==reference[i]['turns'][0]['state'] for i in ids)
    wins=int((delta>0).sum());losses=int((delta<0).sum());n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    rng=np.random.default_rng(17);draws=np.concatenate([delta[rng.integers(0,len(delta),size=(1000,len(delta)))].mean(axis=1) for _ in range(20)])
    return {'n':len(ids),'wins':wins,'losses':losses,'ties':len(ids)-n,'success_difference':float(delta.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist(),'mcnemar_exact_two_sided_p':p}

def holm(pvalues):
    order=sorted(range(len(pvalues)),key=lambda i:pvalues[i]);result=[None]*len(order);previous=0.
    for rank,index in enumerate(order):previous=max(previous,min(1.,(len(order)-rank)*pvalues[index]));result[index]=previous
    return result

def records(model,group,split,protocol):
    ids=protocol['eval'][split]['task_ids'];rows={};sources=[]
    for file in sorted((RUN/'jobs').glob('*/plan.json')):
        plan=read(file);spec=plan.get('spec') or {}
        if spec.get('model')!=model or spec.get('split')!=split:continue
        if group=='bare':
            if not plan['id'].startswith(f'cross-{model.lower()}-bare-'):continue
        elif spec.get('stage')!='final-eval' or spec.get('group')!=group:continue
        folder=file.parent;receipt=read(folder/'retrieval.json');assert receipt['exit_code']==0 and receipt['full_oss_readback_verified']
        assert read(folder/'retrieved/output/completed.json')['passed'];local={}
        for result in (folder/'retrieved/output').glob('*.json'):
            row=read(result)
            if 'task_id' not in row:continue
            task=row['task_id'];assert task not in rows and task not in local and task in ids
            assert row['model']==model and row['model_revision']==protocol['models'][model]['revision']
            assert row['seed']==101 and row['thinking'] is False and type(row['success']) is bool
            assert len(row['turns'])<=50 and 'H20' in row['hardware'] and row['family'] in FAMILIES
            assert all(t['token_count']<=96 for t in row['turns'])
            if group!='bare':assert row['checkpoint_sha256']==spec['checkpoint']['sha256']
            local[task]=row
        assert set(local)==set(spec['items']);rows.update(local)
        sources.append({'result_object':plan['result_object'],'archive_sha256':receipt['archive_sha256'],'full_oss_readback_verified':True,'task_count':len(local)})
    assert set(rows)==set(ids),(model,group,split,'incomplete frozen cohort',len(rows));return rows,sources

def main():
    protocol=read(RUN/'protocol.json');assert protocol['eval']['valid_unseen']['sha256']=='77896e7c57386a18e65a6716824c9a5f738d01c4a87bac15ab5c87a35492675c'
    status=read(RUN/'pipeline-status.json');assert all(p in ('experiments_complete','stopped_by_predefined_train64_gate') for p in status['phases'].values()),'Do not inspect blind scores before all fixed jobs finish'
    result={'hardware':'LingJing NVIDIA H20-141GB','torch':'2.6.0+cu124','transformers':'5.2.0','attention':'native CUDA SDPA','external_paid_API_calls':0,
        'bootstrap_draws':20000,'bootstrap_seed':17,'Holm_family_size':7,'checkpoint_selection':'fixed final steps only','models':{}}
    for model in 'AB':
        gate=read(RUN/(model+'-train-gate.json'));stopped=gate['stop'];summary={'model':protocol['models'][model],'train64_gate':gate,'status':'stopped_by_predefined_train64_gate' if stopped else 'complete','splits':{}}
        for split in ('valid_seen','valid_unseen'):
            groups={};sources={};raw={}
            for group in ('bare',) if stopped else GROUPS:
                raw[group],sources[group]=records(model,group,split,protocol)
                groups[group]={'overall':metrics(list(raw[group].values())),'families':{family:metrics([r for r in raw[group].values() if r['family']==family]) for family in FAMILIES}}
            comparisons=[]
            if not stopped:
                ids=protocol['eval'][split]['task_ids']
                for candidate,reference in PAIRS:
                    entry={'candidate':candidate,'reference':reference,**paired(raw[candidate],raw[reference],ids)}
                    entry['families']={family:paired(raw[candidate],raw[reference],[i for i in ids if raw[candidate][i]['family']==family]) for family in FAMILIES};comparisons.append(entry)
                adjusted=holm([r['mcnemar_exact_two_sided_p'] for r in comparisons])
                for entry,p in zip(comparisons,adjusted):entry['Holm7_adjusted_overall_p']=p
            summary['splits'][split]={'groups':groups,'comparisons':comparisons,'source_archives':sources}
        result['models'][model]=summary
    write(EV/'results.json',result)
    lines=['模型 A 因 Llama-3.1-8B-Instruct 拉取不可用，按预案切换为 Qwen2.5-7B-Instruct（无 QK-Norm）；模型 B 为 Qwen3-14B（no-think）。','',
        '# ALFWorld 跨模型固定协议结果','',
        '全部新增计算使用灵境 H20-141GB、PyTorch 2.6.0+cu124、Transformers 5.2.0 与原生 CUDA SDPA。零付费 API；固定最终检查点，未使用开发或盲测分数调整训练。历史归档与 Retail 独立测试集保持封存。','']
    for model,summary in result['models'].items():
        lines+=['## 模型 '+model,'',f"训练集前 64 局裸通过率：{summary['train64_gate']['successes']}/64（{summary['train64_gate']['success_rate']:.2%}）；状态：`{summary['status']}`。",'',
            '| 分区 | 组别 | 总成功 | Clean | Heat | Cool | PickTwo | 合法率 | go占比 | 连续go≥5 | 往返≥6 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for split,data in summary['splits'].items():
            for group,values in data['groups'].items():
                m=values['overall'];family=[f"{values['families'][f]['successes']}/{values['families'][f]['episodes']}" for f in FAMILIES]
                lines.append(f"| {split} | {group} | {m['successes']}/{m['episodes']} | "+' | '.join(family)+f" | {m['legal_action_rate']:.2%} | {m['go_share']:.2%} | {m['consecutive_go_ge5']} | {m['alternating_go_ge6']} |")
        lines+=['','| 分区 | 配对差 | 胜/负 | 成功率差 pp [95% CI] | 精确 McNemar p | Holm7 p |','|---|---|---:|---:|---:|---:|']
        for split,data in summary['splits'].items():
            for r in data['comparisons']:
                lo,hi=r['ci95'];lines.append(f"| {split} | {r['candidate']} − {r['reference']} | {r['wins']}/{r['losses']} | {r['success_difference']*100:.2f} [{lo*100:.2f}, {hi*100:.2f}] | {r['mcnemar_exact_two_sided_p']:.5g} | {r['Holm7_adjusted_overall_p']:.5g} |")
        lines+=['']
    lines+=['逐任务配对 Bootstrap：20,000 次，seed=17；每个模型、每个分区的七项总体 McNemar 检验独立进行 Holm 校正。四族分层检验为描述性结果。动作计数、训练配置、回滚和归档回读证据见 `evidence/alfworld/cross_model/`。','']
    (ROOT/'reports/alfworld_cross_model_llama31_qwen14b_results.md').write_text('\n'.join(lines));print(json.dumps({'models':{m:v['status'] for m,v in result['models'].items()},'report_written':True}))

if __name__=='__main__':main()
