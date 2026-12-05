"""Verify the Round-2 schedule, qualification, and bitwise rollback."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

import torch
from safetensors.torch import load_file,save_file

from dormant_kv.train_lora import rotating_batches

sys.path.insert(0,str(Path('scripts').resolve()))
from restore_alfworld_kv import restore,tensor_digest

ROOT=Path(__file__).parent
PARENT=ROOT.parent
RUNTIME='2.10.0+rocm7.2.0.gitb6ee5fde 7.2.26015 5.2.0'
SHAPE=(36,8,32,128)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(left,right):
    return torch.equal(left.contiguous().view(torch.int16),right.contiguous().view(torch.int16))


def rollback_pack(base, child, step, child_path):
    payload={}
    patched={}
    for key,parent in base.items():
        delta=child[key].double()-parent.double()
        reconstructed=(child[key].double()-delta).to(parent.dtype)
        indices=(reconstructed.view(torch.int16).flatten()!=parent.view(torch.int16).flatten()).nonzero().flatten()
        original_bits=parent.view(torch.int16).flatten()[indices]
        payload[f'{key}.effective_delta']=delta
        payload[f'{key}.exception_indices']=indices
        payload[f'{key}.exception_bits']=original_bits
        patched[key]=len(indices)
    path=ROOT/f'm2-step-{step:02d}-rollback.safetensors'
    save_file(payload,path,metadata={'child_sha256':digest(child_path),'parent_tensor_sha256':tensor_digest(base)})
    recovered=restore(child_path,path)
    assert all(equal(recovered[key],parent) for key,parent in base.items())
    return {'path':str(path.resolve()),'sha256':digest(path),'exception_elements':patched,'bitwise_verified':True}


def validate():
    folder=ROOT/'train-m2/w00'
    plan,status,receipt=[read(folder/file) for file in ('plan.json','status.json','receipt.json')]
    out=folder/'retrieved/output'
    boot=read(out/'bootstrap-status.json')
    assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
    assert status['exit_code']==boot['exit_code']==0 and (out/'runtime-version.txt').read_text().strip()==RUNTIME
    work=out/'smoke'
    cfg=read(work/'training.json')
    collection=read(ROOT/'collection-summary.json')
    m1=read(PARENT/'stage3b/training-summary.json')['kv']['checkpoints']['46']
    base_path=Path(m1['path'])
    assert digest(base_path)==m1['sha256']==collection['checkpoint_sha256']==plan['base_kv_sha256']
    sources={**dict(zip(('input_sha256','replay_sha256','anchor_sha256'),(
        ROOT/'round2-triggers.jsonl',PARENT/'stage3a/mixed-182.jsonl',PARENT/'stage3b/anchor-182.jsonl')))}
    for key,path in sources.items():
        assert digest(path)==plan[key]==cfg[key]
    assert cfg['input_sha256']==collection['sha256']
    expected={'world_size':8,'examples':collection['unique_triggers'],'anchor_examples':182,'replay_examples':182,
              'teacher':'frozen_bare','ema_alpha':0.,'mode':'no-think','skip_tokens':0,'learning_rate':.001,
              'updates':36,'warmup_steps':4,'min_lr_ratio':.1,'gradient_clip':1.,'seed':17,
              'checkpoint_steps':[18,36],'initial_cache_exact_parent':True,'parent_kv_sha256':m1['sha256'],
              'trainable_parameters':2*math.prod(SHAPE),'round2_ranks':[0,1],'replay_ranks':[2,3],
              'dorm_ranks':[4,5,6,7],'prefix_init_shape':list(SHAPE)}
    for key,value in expected.items():
        if cfg.get(key)!=value:
            raise ValueError((key,cfg.get(key),value))
    steps=lines(work/'steps.jsonl')
    assert [r['step'] for r in steps]==list(range(1,37))
    assert all(r['samples']==8 and r['samples_wake']==r['samples_dorm']==4 and
               math.isfinite(r['gradient_norm']) and math.isfinite(r['loss']) for r in steps)
    draws={(rank,d['step']):d for rank in range(8) for d in lines(work/f'draws-rank-{rank:02d}.jsonl')}
    schedule=list(rotating_batches(((collection['unique_triggers'],2),(182,2),(182,4)),17,36))
    assert len(draws)==288
    by_source=Counter()
    for step,(new,replay,dorm) in enumerate(schedule,1):
        s=steps[step-1]
        counts=Counter()
        for rank,idx in enumerate(new+replay+dorm):
            d=draws[rank,step]
            stream='wake' if rank<4 else 'dorm'
            source='round2' if rank<2 else 'replay' if rank<4 else 'anchor'
            assert d['row_index']==idx and d['seed']==17+step*8+rank and d['stream']==stream
            assert d.get('source','anchor')==source
            counts[stream]+=d['admissible']
            by_source[source]+=d['admissible']
        assert counts['wake']==s['valid_wake'] and counts['dorm']==s['valid_dorm']
        assert counts['wake']+counts['dorm']==s['valid']
        assert math.isclose((s['loss_wake']+s['loss_dorm'])/2,s['loss'],abs_tol=1e-6)
        fraction=step/4 if step<=4 else .1+.9*.5*(1+math.cos(math.pi*(step-4)/32))
        assert math.isclose(s['lr'],.001*fraction,rel_tol=1e-11)
    base=load_file(base_path)
    assert all(v.shape==SHAPE and v.dtype==torch.bfloat16 for v in base.values())
    artifacts={}
    for step in (18,36):
        path=work/f'kv-prefix-step-{step:06d}.safetensors'
        learned=work/f'residual-delta-step-{step:06d}.safetensors'
        child,raw=load_file(path),load_file(learned)
        assert set(child)==set(base)=={'keys','values'} and set(raw)=={'delta_keys','delta_values'}
        for key,value in child.items():
            assert value.shape==SHAPE and value.dtype==torch.bfloat16
            assert raw[f'delta_{key}'].shape==SHAPE and raw[f'delta_{key}'].dtype==torch.float32
            assert equal((base[key]+raw[f'delta_{key}']).to(value.dtype),value)
        artifacts[str(step)]={'path':str(path.resolve()),'size':path.stat().st_size,'sha256':digest(path),
                              'learned_delta_sha256':digest(learned),'rollback':rollback_pack(base,child,step,path)}
    valid=sum(r['valid'] for r in steps)
    wake=mean(r['loss_wake'] for r in steps[-4:])
    dorm=mean(r['loss_dorm'] for r in steps[-4:])
    checks={'legality':valid/288>=.90,'wake_kl':wake<.25,'dorm_kl':dorm<.15}
    result={'eligible':all(checks.values()),'gate_checks':checks,'training_task_id':receipt['task_id'],
            'config':cfg,'checkpoints':artifacts,'online_legal':[valid,288],'last_four_wake_kl':wake,
            'last_four_dorm_kl':dorm,'valid_by_source':dict(by_source),
            'peak_gradient':max(r['gradient_norm'] for r in steps),
            'samples_by_source':{'round2':72,'replay':72,'anchor':144}}
    (ROOT/'training-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Round-2 release',checks,valid,wake,dorm,flush=True)
    return result


def prepare(result):
    from release import released

    if not released(result):
        return
    artifact=result['checkpoints']['36']
    path=Path(artifact['path'])
    assert digest(path)==artifact['sha256']
    key=f"visual-intelligence/example-namespace/trace-base/alfworld/stage3c/{artifact['sha256']}/m2-step36.safetensors"
    subprocess.run(['/usr/local/bin/ossutil','cp','-f',str(path),'oss://trace-example-bucket/'+key],
                   check=True,capture_output=True)
    root=ROOT/'eval-m2'
    root.mkdir(exist_ok=True)
    families=['Clean','Heat','Cool','PickTwo']
    asset=root/'kv-asset.json'
    asset.write_text(json.dumps({'object_key':key,'sha256':artifact['sha256'],'size':artifact['size'],'families':families,'step':36})+'\n')
    textworld=next(Path('work/alfworld-uv-cache/sdists-v11/index').glob('*/textworld/1.8.0/*/src'))
    shared=PARENT/'dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json'
    ref=read(PARENT/'bare-gate1-v1/w00/plan.json')
    from concurrent.futures import ThreadPoolExecutor
    def bundle(i):
        folder=root/f'w{i:02d}'
        if not (folder/'plan.json').exists():
            subprocess.run([sys.executable,'scripts/nebula/prepare_alfworld_baseline.py','--run-dir',str(folder),
                '--run-id',f'trace-alfworld-stage3c-m2-step36-w{i:02d}','--data-dir','work/alfworld-assets/json_2.1.1',
                '--textworld-source',str(textworld),'--kv-asset',str(asset),'--dependencies-asset',str(shared),
                '--seed','101','--modes','no-think','--families',*families,'--per-family','0','--environment-feedback',
                '--shards','46','--shard',str(i)],check=True,stdout=subprocess.DEVNULL)
        plan=read(folder/'plan.json')
        assert plan['kv_sha256']==artifact['sha256']
        assert all(plan[k]==ref[k] for k in ('model_revision','data_zip_sha256','seed','modes','split','environment_feedback'))
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(bundle,range(46)))


if __name__=='__main__':
    prepare(validate())
