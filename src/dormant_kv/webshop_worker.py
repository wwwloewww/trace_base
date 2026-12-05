"""Independent resident GPU actors, only on explicitly allowed train/dev IDs."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback
import urllib.request

def write(path,data):
    pending=path.with_suffix('.pending');pending.write_text(json.dumps(data,ensure_ascii=False)+'\n');pending.replace(path)

def actor(rank,a,spec):
    output=a.output_dir/f'rank-{rank}';output.mkdir(exist_ok=True)
    try:
        import jdk4py
        os.environ['JAVA_HOME']=str(jdk4py.JAVA_HOME)
        import torch
        torch.cuda.set_device(rank);torch.set_num_threads(2)
        from .webshop_env import TaskGate,WebShopEpisode,build_server
        from .webshop_rollout import WebShopPolicy,run_episode,collect_flips
        gate=TaskGate(a.repo_dir/'manifests/webshop_stage1.json')
        transfer=json.loads((a.repo_dir/'private-transfer.json').read_text())
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for item in spec['items']:gate.require(item['task_id'],item['split'])
        start=time.monotonic();policy=WebShopPolicy(a.model_dir)
        loaded=time.monotonic()-start
        assert policy.model.dtype==torch.bfloat16 and not any(p.requires_grad for p in policy.model.parameters())
        runtime=build_server(a.site,a.site/'data')
        write(output/'runtime.json',{'rank':rank,'device':torch.cuda.get_device_name(rank),
            'device_memory_bytes':torch.cuda.get_device_properties(rank).total_memory,
            'model_load_seconds':loaded,'torch':torch.__version__,'hip':torch.version.hip,
            'model_dtype':str(policy.model.dtype),'all_model_parameters_frozen':True,
            'packages':{name:importlib.metadata.version(name)
                for name in {d.metadata['Name'] for d in importlib.metadata.distributions()}},
            'loaded_versions':{'torch':torch.__version__,
                'transformers':__import__('transformers').__version__,
                'spacy':__import__('spacy').__version__,'numpy':__import__('numpy').__version__},
            'model_revision':spec['model_revision'],'native_goal_count':len(runtime[1].goals)})
        manifest=gate.manifest;assert len(runtime[1].goals)==manifest['goal_count']
        # Cross-platform replay verifies the Mac-frozen trace in this Linux runtime.
        reference=json.loads((a.repo_dir/'replay-reference.json').read_text())
        for record in reference:
            ep=WebShopEpisode(a.site,a.site/'data',manifest,record['task_id'],'train',runtime=runtime)
            states=[asdict(ep.current)]
            for action in record['actions']:states.append(asdict(ep.step(action)))
            # Normalize tuples just as JSON does; equality includes every observation and score.
            assert json.loads(json.dumps(states))==record['first'],'Cross-platform replay mismatch'
        write(output/'replay-check.json',{'passed':True,'task_count':len(reference)})
        for item in spec['items'][rank::spec['gpus']]:
            key=item['task_id']+'-'+item['mode']+('-collect' if item.get('collect') else '')
            path=output/f'{key}.json'
            if path.exists():continue
            episode=WebShopEpisode(a.site,a.site/'data',manifest,item['task_id'],item['split'],runtime=runtime)
            thinking=item['mode']=='think';seed=17 if item['split']=='train' else 101
            start=time.monotonic()
            if item.get('collect'):
                result=collect_flips(episode,policy,thinking,seed,max_depth=3,max_branches=16)
            else:result=run_episode(episode,policy,thinking,seed)
            result['runtime_rank']=rank;result['model_revision']=spec['model_revision']
            result['wall_seconds']=time.monotonic()-start
            write(path,result)
            if key in transfer.get('episode_puts',{}):
                try:
                    request=urllib.request.Request(transfer['episode_puts'][key],data=path.read_bytes(),
                        method='PUT',headers={'Content-Type':'application/json'})
                    with opener.open(request,timeout=120) as response:assert response.status==200
                except Exception as exc:
                    print(json.dumps({'rank':rank,'episode_upload_failed':key,'error_type':type(exc).__name__}),flush=True)
            print(json.dumps({'rank':rank,'item':key,'seconds':result['wall_seconds'],
                'score':result.get('score'),'flips':len(result.get('flips',[]))}),flush=True)
        write(output/'completed.json',{'passed':True})
    except Exception:
        write(output/'error.json',{'traceback':traceback.format_exc()});raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--site',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    spec=json.loads((a.repo_dir/'webshop-run.json').read_text())
    import torch
    assert torch.version.hip and torch.cuda.device_count()>=spec['gpus']
    a.output_dir.mkdir(parents=True,exist_ok=True)
    ctx=mp.get_context('spawn');workers=[ctx.Process(target=actor,args=(i,a,spec)) for i in range(spec['gpus'])]
    for child in workers:child.start()
    for child in workers:child.join()
    assert all(c.exitcode==0 for c in workers),'At least one WebShop GPU actor failed'
    write(a.output_dir/'completed.json',{'passed':True,'gpus':spec['gpus'],'items':len(spec['items'])})

if __name__=='__main__':main()
