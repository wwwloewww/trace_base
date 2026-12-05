"""Verify the frozen training budget, exact data schedule, and chosen checkpoint."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from safetensors import safe_open
from dormant_kv.train_lora import balanced_batches

ROOT=Path(__file__).parent
RUNTIME='2.10.0+rocm7.2.0.gitb6ee5fde 7.2.26015 5.2.0'
SHAPE=[36,8,32,128]


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verb(action):
    return action.split()[0] if action and action.split() else '(未提取动作)'


def validate(name):
    folder=ROOT/f'train-{name}'/'w00'
    plan,status,receipt=[read(folder/f) for f in ('plan.json','status.json','receipt.json')]
    out=folder/'retrieved/output'
    boot=read(out/'bootstrap-status.json')
    assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
    assert status['exit_code']==boot['exit_code']==0 and (out/'runtime-version.txt').read_text().strip()==RUNTIME
    work=out/'smoke'; configuration=read(work/'training.json')
    pool=ROOT.parent/'stage3a/mixed-182.jsonl'; sha=digest(pool)
    anchors=ROOT/'anchor-182.jsonl'; anchor_sha=digest(anchors)
    provenance=read(ROOT/'anchor-manifest.json')
    assert sha==plan['input_sha256']==provenance['wake_sha256']
    assert digest(Path(plan['bundle'])/'counterfactuals.jsonl')==sha
    assert anchor_sha==plan['anchor_sha256']==provenance['anchor_sha256']
    assert digest(Path(plan['bundle'])/'anchor-182.jsonl')==anchor_sha
    assert plan['split']=='train' and plan['matched_schedule']
    kv=name=='kv'
    peak=.002 if kv else .0001
    expected={'carrier':'kv-residual' if kv else 'lora','learning_rate':peak,'examples':182,
              'mode':'no-think','world_size':8,'updates':46,'seed':17,'skip_tokens':0,'loss':'forward_kl',
              'warmup_steps':4,'gradient_clip':1.,'min_lr_ratio':.1,'steps_per_epoch':46,
              'input_sha256':sha,'checkpoint_steps':[23,46],
              'teacher':'frozen_bare','ema_alpha':0.,'anchor_examples':182,'anchor_sha256':anchor_sha,
              'wake_ranks':[0,1,2,3],'dorm_ranks':[4,5,6,7]}
    for k,v in expected.items():
        assert configuration[k]==v,(name,k,configuration.get(k),v)
    if kv:
        v2b=read(ROOT.parent/'kv-gate1b-v2b/w00/retrieved/output/smoke/training.json')
        assert configuration['slots']==32 and configuration['prefix_init_shape']==SHAPE
        assert configuration['trainable_parameters']==2*math.prod(SHAPE)
        assert all(configuration[k]==v2b[k] for k in ('prefix_init_text','prefix_init_token_ids'))
    else:
        assert configuration['rank']==16 and configuration['alpha']==32

    steps=lines(work/'steps.jsonl')
    assert [s['step'] for s in steps]==list(range(1,47))
    assert [s['samples'] for s in steps]==[8]*46
    assert all(math.isfinite(s['loss']) and math.isfinite(s['gradient_norm']) and
               0<=s['valid']<=s['samples'] and s['scored_tokens']>=s['samples']-s['empty_completions'] for s in steps)
    for row in steps:
        step=row['step']
        fraction=step/4 if step<=4 else .1+.9*.5*(1+math.cos(math.pi*(step-4)/42))
        assert math.isclose(row['lr'],peak*fraction,rel_tol=1e-11)
    sequences=[lines(work/f'draws-rank-{rank:02d}.jsonl') for rank in range(8)]
    draws={(rank,d['step']):d for rank,seq in enumerate(sequences) for d in seq}
    assert len(draws)==sum(map(len,sequences))==368
    order=list(balanced_batches(182,182,17,46))
    for step,(wake,dorm) in enumerate(order,1):
        row=steps[step-1]
        for stream,pool_rows,start_rank in [('wake',wake,0),('dorm',dorm,4)]:
            assert row[f'samples_{stream}']==4 and math.isfinite(row[f'loss_{stream}'])
            count=0
            for offset,idx in enumerate(pool_rows):
                rank=start_rank+offset
                draw=draws[rank,step]
                assert draw['stream']==stream and draw['row_index']==idx and draw['seed']==17+step*8+rank
                count+=draw['admissible']
            assert count==row[f'valid_{stream}']
        assert row['valid']==row['valid_wake']+row['valid_dorm']
        assert math.isclose(row['loss'],(row['loss_wake']+row['loss_dorm'])/2,abs_tol=1e-6)
    scores={'admissible_actions':sum(s['valid'] for s in steps),'samples':sum(s['samples'] for s in steps),
            'last_four_kl':mean(s['loss'] for s in steps[-4:]),
            'last_four_wake_kl':mean(s['loss_wake'] for s in steps[-4:]),
            'last_four_dorm_kl':mean(s['loss_dorm'] for s in steps[-4:]),
            'valid_wake':sum(s['valid_wake'] for s in steps),'valid_dorm':sum(s['valid_dorm'] for s in steps),'peak_gradient':max(s['gradient_norm'] for s in steps),
            'cold_valid':configuration['cold_start_valid'],
            'action_verbs':dict(Counter(verb(d['action']) for d in draws.values())),
            'invalid_action_verbs':dict(Counter(verb(d['action']) for d in draws.values() if not d['admissible']))}
    scores['action_verbs_by_stream']={stream:dict(Counter(verb(d['action']) for d in draws.values() if d['stream']==stream))
                                      for stream in ('wake','dorm')}
    checks={'legality':scores['admissible_actions']/scores['samples']>=.9,
            'wake_kl':scores['last_four_wake_kl']<.25,'dorm_kl':scores['last_four_dorm_kl']<.15}
    artifacts={}
    for step in (23,46):
        tag='kv-prefix' if kv else 'lora'
        path=work/f'{tag}-step-{step:06d}.safetensors'
        with safe_open(path,framework='np') as checkpoint:
            keys=checkpoint.keys()
            if kv:
                assert set(keys)=={'keys','values'}
                assert all(checkpoint.get_slice(k).get_shape()==SHAPE and
                           checkpoint.get_slice(k).get_dtype()=='BF16' for k in keys)
            else:
                assert len(keys)==504 and all(k.endswith(('.lora_a','.lora_b')) for k in keys)
                assert all(checkpoint.get_slice(k).get_shape()[0 if k.endswith('.lora_a') else 1]==16 for k in keys)
                assert sum(math.prod(checkpoint.get_slice(k).get_shape()) for k in keys)==configuration['trainable_parameters']
        artifacts[str(step)]={'sha256':digest(path),'size':path.stat().st_size,'path':str(path.resolve())}
    if kv:
        import torch
        from safetensors.torch import load_file
        init=load_file(ROOT.parent/'kv-gate1b-final/init-export/w00/retrieved/output/smoke/kv-prefix-step-000000.safetensors')
        final=load_file(artifacts['46']['path'])
        changed={k:int(torch.count_nonzero(final[k][:,:,:1]!=init[k][:,:,:1])) for k in init}
        assert all(changed.values())
        scores['changed_slot_zero_elements']=changed
    return {'name':name,'training_task_id':receipt['task_id'],'runtime':RUNTIME,'config':configuration,
            'scores':scores,'gate_checks':checks,'eligible':all(checks.values()),
            'checkpoints':artifacts,'schedule_sha256':hashlib.sha256(json.dumps(order).encode()).hexdigest()}


def main():
    result={name:validate(name) for name in ('kv','lora')}
    assert result['kv']['schedule_sha256']==result['lora']['schedule_sha256']
    assert result['kv']['config']['input_sha256']==result['lora']['config']['input_sha256']
    assert result['kv']['config']['anchor_sha256']==result['lora']['config']['anchor_sha256']
    (ROOT/'training-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,value in result.items():
        print(name,value['scores'],'eligible',value['eligible'])


if __name__=='__main__':
    main()
