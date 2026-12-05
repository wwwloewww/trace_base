"""Matched W2-b acceptance and eight predeclared paired contrasts."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import summarize_webshop_w2 as w2
from summarize_webshop_stage1 import metrics,records
from dormant_kv.webshop_env import TaskGate

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/webshop/stage2b_gap_aware_dorm';EV=ROOT/'evidence/webshop/stage2b'
GROUPS=('dormant-kv','dormant-lora','offline-sft-lora')
COMPARISONS=[(g,'w2-'+g) for g in GROUPS]+[(g,'bare') for g in GROUPS]+[
    ('dormant-lora','offline-sft-lora'),('dormant-kv','dormant-lora')]
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def training_summary():
    w2.RUN=RUN;w2.EV=EV;w2.GROUPS=GROUPS
    result=w2.training_summary();matched={}
    for group in GROUPS:
        old=ROOT/'runs/webshop/stage2_anchor_2x2/train'/group/'w02/retrieved/output/smoke'
        new=list((RUN/'train'/group).glob('*/retrieved/output/smoke/training.json'));assert len(new)==1
        folder=new[0].parent;prior=json.loads((old/'training.json').read_text());current=json.loads(new[0].read_text())
        for key in ('learning_rate','carrier','objective','sampling','updates','warmup_steps','min_lr_ratio',
            'gradient_clip','seed','seed_stride','skip_tokens','mode','world_size','ema_alpha','trainable_parameters',
            'checkpoint_steps','teacher','loss_normalization'):
            assert prior[key]==current[key],(group,key)
        draws=[]
        for rank in range(8):
            a=w2.lines(old/f'draws-rank-{rank:02d}.jsonl');b=w2.lines(folder/f'draws-rank-{rank:02d}.jsonl')
            fields=('step','row_index','seed','stream','task_id') if rank<4 else ('step','row_index','seed','stream')
            left=[tuple(r[k] for k in fields) for r in a];right=[tuple(r[k] for k in fields) for r in b]
            assert left==right,(group,rank)
            if rank<4:draws+=right
        matched[group]={'wake_exposures':len(draws),'all_188_wake_rows_order_seeds_task_ids_match_W2':True,
            'all_dorm_indices_order_and_seeds_match_W2':True,'core_hyperparameters_match_W2':True,
            'wake_draws_sha256':hashlib.sha256(json.dumps(draws,separators=(',',':')).encode()).hexdigest()}
    result.update(matched_to_archived_W2=True,stage='W2-b');write(EV/'training-summary.json',result)
    write(EV/'matched-w2-draws.json',matched);return result

def load_new(group,expected,checkpoint_sha):
    root=RUN/'eval'/group;found={}
    runtime_files=list(root.glob('*/retrieved/output/smoke/rank-*/runtime.json'));assert len(runtime_files)==100
    for file in runtime_files:
        r=json.loads(file.read_text());assert 'MI308X' in r['device'] and r['group']==group and r['checkpoint_step']==47
        assert r['checkpoint_sha256']==checkpoint_sha and json.loads((file.parent/'replay-check.json').read_text())['passed']
    for file in sorted(root.glob('*/retrieved/output/smoke/rank-*/webshop-*.json')):
        if file.name.endswith('-upload-error.json'):continue
        r=json.loads(file.read_text());assert r['split']=='dev' and r['task_id'] in expected and not r['thinking']
        assert r['checkpoint_step']==47 and r['checkpoint_sha256']==checkpoint_sha and r['group']==group
        assert r['task_id'] not in found,'Unexpected duplicate dev episode'
        found[r['task_id']]=r
    assert set(found)==expected;return list(found.values())

def old_cohort(group,expected):
    found={}
    for file in sorted((ROOT/'runs/webshop/stage2_anchor_2x2/eval'/group).glob('*/retrieved/output/smoke/rank-*/webshop-*.json')):
        if file.name.endswith('-upload-error.json'):continue
        r=json.loads(file.read_text());assert r['split']=='dev' and r['task_id'] in expected and r['checkpoint_step']==47
        assert r['task_id'] not in found;found[r['task_id']]=r
    assert set(found)==expected;return list(found.values())

def dev_summary():
    training=json.loads((EV/'training-summary.json').read_text());assert training['all_training_complete']
    ids=TaskGate(ROOT/'manifests/webshop_stage1.json').manifest['dev_cohort'];expected=set(ids)
    cohorts={'bare':[r for r in records(ROOT/'runs/webshop/stage1_baseline_and_pools') if r['split']=='dev' and not r['thinking']]}
    old_summary=json.loads((ROOT/'evidence/webshop/stage2/cohort-results.json').read_text())['groups']
    for g in GROUPS:cohorts['w2-'+g]=old_cohort(g,expected)
    for g in GROUPS:cohorts[g]=load_new(g,expected,training['groups'][g]['checkpoints']['47']['sha256'])
    results={};scores={}
    categories=('search','click[product]','click[option]','click[Buy Now]','click[details]','click[Back/Next/Prev]')
    for g,rows in cohorts.items():
        by_id={r['task_id']:r for r in rows};assert len(rows)==100 and set(by_id)==expected
        a=np.array([by_id[i]['score'] for i in ids],dtype=float);scores[g]=a;m=metrics(rows)
        if g=='bare' or g.startswith('w2-'):
            prior=old_summary[g.removeprefix('w2-')]
            assert m['successes']==prior['successes'] and abs(m['mean_score']-prior['mean_score'])<1e-12
        buy=sum(any(t['action_type']=='click[Buy Now]' for t in r['turns']) for r in rows)
        m.update(buy_episodes=buy,buy_episode_share=buy/100,
            purchase_precision=m['successes']/buy if buy else None,
            action_shares={k:m['action_types'].get(k,0)/m['steps'] for k in categories},
            strict_success_ci95=w2.bootstrap_ci((a==1).astype(float)),mean_score_ci95=w2.bootstrap_ci(a))
        results[g]=m
    contrasts=[{'a':a,'b':b,**w2.paired(scores[a],scores[b])} for a,b in COMPARISONS]
    for key,new in [('mcnemar_exact_two_sided_p','mcnemar_holm8_p'),('paired_permutation_two_sided_p','permutation_holm8_p')]:
        for r,p in zip(contrasts,w2.holm([r[key] for r in contrasts])):r[new]=p
    hypothesis={}
    for g in GROUPS:
        relevant=[r for r in contrasts if r['a']==g and r['b'] in ('bare','w2-'+g)]
        hypothesis[g]={'strict_and_mean_point_improvements_vs_bare_and_matched_W2':all(
            r['success_difference']>0 and r['mean_score_difference']>0 for r in relevant),
            'both_metrics_significant_vs_both_comparators_holm8':all(r['success_difference']>0 and r['mean_score_difference']>0
                and r['mcnemar_holm8_p']<.05 and r['permutation_holm8_p']<.05 for r in relevant)}
    write(EV/'cohort-results.json',{'groups':results,'dev_tasks':100,'new_episodes':300,'bare_and_W2_reused':True,'test_sessions_opened':0})
    write(EV/'dev-task-scores.json',[{'task_id':identifier,**{g:float(s[i]) for g,s in scores.items()}} for i,identifier in enumerate(ids)])
    write(EV/'paired-summary.json',{'comparisons':contrasts,'bootstrap_draws':20000,'seed':17,
        'permutation_draws_if_not_exact':200000,'multiplicity':'Holm8, separate success and score families','hypothesis':hypothesis})
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('train','dev'),required=True);a=p.parse_args()
    print(json.dumps(training_summary() if a.stage=='train' else dev_summary(),indent=2))
