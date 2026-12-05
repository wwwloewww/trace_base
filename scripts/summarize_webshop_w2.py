"""W2 train acceptance and predeclared paired dev analysis; no test sessions."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from summarize_webshop_stage1 import metrics,records

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/webshop/stage2_anchor_2x2'
EV=ROOT/'evidence/webshop/stage2'
GROUPS=('dormant-kv','unanchored-kv','dormant-lora','unanchored-lora','offline-sft-lora')
COMPARISONS=[('dormant-kv','unanchored-kv'),('dormant-lora','unanchored-lora')]+[(g,'bare') for g in GROUPS]+[
    ('dormant-lora','offline-sft-lora'),('dormant-kv','offline-sft-lora'),('dormant-kv','dormant-lora')]

def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def lines(path):return [json.loads(l) for l in path.read_text().splitlines()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def training_summary():
    from dormant_kv.webshop_training import schedule,draw_seed
    output={};draws={};expected=schedule()
    for group in GROUPS:
        candidates=sorted((RUN/'train'/group).glob('*/retrieved/output/smoke/completed.json'))
        assert len(candidates)==1,(group,'Need exactly one completed production attempt')
        folder=candidates[0].parent;config=json.loads((folder/'training.json').read_text())
        assert json.loads((folder.parents[2]/'retrieval.json').read_text())['worker_exit']==0
        assert json.loads(candidates[0].read_text())['completed_steps']==47
        assert config['updates']==47 and config['seed_stride']==8 and config['ema_alpha']==0
        assert config['teacher']==('none_offline_labels' if group=='offline-sft-lora' else 'frozen_bare')
        steps=lines(folder/'steps.jsonl');assert [s['step'] for s in steps]==list(range(1,48))
        world=config['world_size'];ranks=[]
        for rank in range(world):
            rows=lines(folder/f'draws-rank-{rank:02d}.jsonl');assert len(rows)==47
            stream=1 if rank>=4 else 0;column=rank-4 if rank>=4 else rank
            assert [(r['step'],r['row_index'],r['seed']) for r in rows]==[
                (step,expected[step-1][stream][column],draw_seed(step,rank)) for step in range(1,48)]
            assert all(r['stream']==('dorm' if rank>=4 else 'wake') for r in rows)
            ranks.append(rows)
        wake=[r for rank in ranks for r in rank if r['stream']=='wake']
        assert sorted(r['row_index'] for r in wake)==list(range(188))
        draws[group]=[[ (r['step'],r['row_index'],r['seed'],r['task_id']) for r in rank] for rank in ranks[:4]]
        all_rows=[r for rank in ranks for r in rank]
        numeric=[s[k] for s in steps for k in ('loss','loss_wake','gradient_norm','lr')]
        numeric += [s['loss_dorm'] for s in steps if s['loss_dorm'] is not None]
        finite=all(math.isfinite(n) for n in numeric)
        offline=group=='offline-sft-lora'
        collapse=not offline and all(s['visible_empty_completions']==world for s in steps[-4:])
        assert finite and not collapse,(group,'Predeclared finite/non-collapse gate failed')
        names=('kv-prefix' if config['carrier']=='kv' else 'lora')
        checkpoints={str(n):{'path':str(folder/f'{names}-step-{n:06d}.safetensors'),
            'sha256':sha(folder/f'{names}-step-{n:06d}.safetensors')} for n in (24,47)}
        valid=sum(r['admissible'] for r in all_rows)/len(all_rows)
        wake_last=float(np.mean([s['loss_wake'] for s in steps[-4:]]))
        dorm_last=float(np.mean([s['loss_dorm'] for s in steps[-4:]])) if world==8 else None
        reference=None if offline else valid>=.90 and wake_last<.25 and (dorm_last is None or dorm_last<.15)
        output[group]={'completed_steps':47,'world_size':world,'trainable_parameters':config['trainable_parameters'],
            'teacher':config['teacher'],'ema_alpha':config['ema_alpha'],'wake_exposures':len(wake),
            'dorm_exposures':sum(r['stream']=='dorm' for r in all_rows),
            'online_legal_action_rate':None if offline else valid,'last_four_wake_loss':wake_last,
            'last_four_dorm_loss':dorm_last,'loss_type':'completion_ce' if offline else 'full_sequence_forward_kl',
            'preclip_gradient_peak':max(s['gradient_norm'] for s in steps),
            'visible_empty_generations':None if offline else sum(r['visible_empty'] for r in all_rows),
            'truncated_generations':None if offline else sum(r['truncated'] for r in all_rows),
            'online_action_distribution':None if offline else dict(Counter(r['action_type'] for r in all_rows)),
            'finite':finite,'persistent_all_empty_collapse':collapse,'step47_released':True,
            'reference_gate_passed':reference,'checkpoints':checkpoints,
            'loss_normalization':config['loss_normalization']}
    assert all(draws[g]==draws['dormant-kv'] for g in GROUPS)
    result={'groups':output,'all_188_wake_draws_and_seeds_matched':True,'all_training_complete':True,
        'test_sessions_opened':0,'reference_thresholds_are_nonblocking':True}
    write(EV/'training-summary.json',result);return result

def exact_mcnemar(wins,losses):
    n=wins+losses
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.

def permutation_p(delta,draws=200000):
    # Paired sign-flip null. Exact for small nonzero support, Monte Carlo otherwise.
    d=delta[delta!=0];observed=abs(float(d.sum()));n=len(d)
    if not n:return 1.,'exact'
    if n<=18:
        codes=np.arange(2**n,dtype=np.uint32)[:,None]
        values=(1-2*((codes>>np.arange(n))&1).astype(np.int8))@d
        return float(np.mean(np.abs(values)>=observed-1e-12)),'exact'
    rng=np.random.default_rng(17);extreme=0
    for start in range(0,draws,2000):
        signs=rng.integers(0,2,size=(min(2000,draws-start),n),dtype=np.int8)*2-1
        extreme+=int(np.count_nonzero(np.abs(signs@d)>=observed-1e-12))
    return (extreme+1)/(draws+1),'monte_carlo_200000_plus_one'

def bootstrap_ci(values):
    rng=np.random.default_rng(17);samples=[]
    for _ in range(20):samples.append(values[rng.integers(0,len(values),size=(1000,len(values)))].mean(axis=1))
    return np.quantile(np.concatenate(samples),[.025,.975]).tolist()

def paired(a,b):
    binary=(a==1).astype(float)-(b==1).astype(float);delta=a-b
    wins=int(np.count_nonzero(binary>0));losses=int(np.count_nonzero(binary<0))
    p,method=permutation_p(delta)
    return {'n':len(a),'paired_wins':wins,'paired_losses':losses,'ties':len(a)-wins-losses,
        'success_difference':float(binary.mean()),'success_difference_ci95':bootstrap_ci(binary),
        'mcnemar_exact_two_sided_p':exact_mcnemar(wins,losses),'mean_score_difference':float(delta.mean()),
        'mean_score_difference_ci95':bootstrap_ci(delta),'paired_permutation_two_sided_p':p,
        'permutation_method':method}

def holm(values):
    order=np.argsort(values);adjusted=np.empty(len(values));previous=0.
    for k,i in enumerate(order):previous=max(previous,min(1.,values[i]*(len(values)-k)));adjusted[i]=previous
    return adjusted.tolist()

def cohorts_summary():
    from dormant_kv.webshop_env import TaskGate
    ids=TaskGate(ROOT/'manifests/webshop_stage1.json').manifest['dev_cohort'];expected=set(ids)
    assert json.loads((EV/'training-summary.json').read_text())['all_training_complete']
    cohorts={};bare=[r for r in records(ROOT/'runs/webshop/stage1_baseline_and_pools') if r['split']=='dev' and not r['thinking']]
    assert len(bare)==100 and sum(r['score']==1 for r in bare)==5
    assert abs(np.mean([r['score'] for r in bare])-.2507261904761905)<1e-12
    cohorts['bare']=bare
    for group in GROUPS:
        found={}
        runtimes=list((RUN/'eval'/group).glob('*/retrieved/output/smoke/rank-*/runtime.json'))
        assert len(runtimes)==100,(group,'Need all 100 actor runtime records')
        for file in runtimes:
            runtime=json.loads(file.read_text())
            assert 'MI308X' in runtime['device'] and runtime['checkpoint_step']==47 and runtime['group']==group
            expected_sha=json.loads((EV/'training-summary.json').read_text())['groups'][group]['checkpoints']['47']['sha256']
            assert runtime['checkpoint_sha256']==expected_sha
            assert json.loads((file.parent/'replay-check.json').read_text())['passed']
        for file in sorted((RUN/'eval'/group).glob('*/retrieved/output/smoke/rank-*/webshop-*.json')):
            if file.name.endswith('-upload-error.json'):continue
            row=json.loads(file.read_text());assert row['split']=='dev' and row['task_id'] in expected
            assert row['group']==group and row['checkpoint_step']==47 and not row['thinking']
            key=row['task_id']
            if key in found:assert row==found[key],('Inconsistent duplicate',group,key)
            found[key]=row
        assert set(found)==expected,(group,'Incomplete dev cohort',len(found))
        cohorts[group]=list(found.values())
    result={};scores={}
    for group,rows in cohorts.items():
        by_id={r['task_id']:r for r in rows};assert set(by_id)==expected and len(rows)==100
        a=np.array([by_id[i]['score'] for i in ids],dtype=float);scores[group]=a
        m=metrics(rows);buy=sum(any(t['action_type']=='click[Buy Now]' for t in r['turns']) for r in rows)
        m.update(strict_success_ci95=bootstrap_ci((a==1).astype(float)),mean_score_ci95=bootstrap_ci(a),
            buy_episodes=buy,buy_episode_share=buy/100,
            action_shares={k:m['action_types'].get(k,0)/m['steps'] for k in
                ('search','click[product]','click[option]','click[Buy Now]','click[details]','click[Back/Next/Prev]')})
        result[group]=m
    contrasts=[{'a':a,'b':b,**paired(scores[a],scores[b])} for a,b in COMPARISONS]
    for key,new in [('mcnemar_exact_two_sided_p','mcnemar_holm10_p'),('paired_permutation_two_sided_p','permutation_holm10_p')]:
        for row,p in zip(contrasts,holm([r[key] for r in contrasts])):row[new]=p
    write(EV/'cohort-results.json',{'groups':result,'tasks':100,'paired_by':'task_id','test_sessions_opened':0,
        'bare_reused_without_rerun':True})
    write(EV/'paired-summary.json',{'comparisons':contrasts,'bootstrap_draws':20000,'seed':17,
        'permutation_draws_if_not_exact':200000,'confidence_level':.95,'multiplicity':'raw and Holm over 10 predeclared contrasts'})
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('train','dev'),required=True);a=p.parse_args()
    print(json.dumps(training_summary() if a.stage=='train' else cohorts_summary(),indent=2))
