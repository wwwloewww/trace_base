"""Fixed Step-47 adapter evaluation on the original 100 dev IDs only."""
import argparse
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
import urllib.request

def write(p,r):p.write_text(json.dumps(r,ensure_ascii=False)+'\n')

def actor(rank,a,spec):
    out=a.output_dir/f'rank-{rank}';out.mkdir(exist_ok=True)
    try:
        import jdk4py
        os.environ['JAVA_HOME']=str(jdk4py.JAVA_HOME)
        import torch
        torch.cuda.set_device(rank);torch.set_num_threads(2)
        from safetensors.torch import load_file
        from trace_base.kv_prefix import FrozenKVPrefix
        from trace_base.lora import FrozenLoRA
        from .webshop_training import TrainingPolicy
        from .webshop_rollout import run_episode
        from .webshop_env import TaskGate,WebShopEpisode,build_server
        gate=TaskGate(a.repo_dir/'manifests/webshop_stage1.json')
        expected=set(gate.manifest['dev_cohort'])
        assert all(i in expected for i in spec['items']) and len(set(spec['items']))==len(spec['items'])
        start=time.monotonic();policy=TrainingPolicy(a.model_dir)
        adapter=(FrozenKVPrefix(policy.model,slots=32,seed=17) if spec['carrier']=='kv'
            else FrozenLoRA(policy.model,rank=16,alpha=32,seed=17))
        state=load_file(a.model_dir/'adapter.safetensors',device='cuda')
        parameters=adapter.adapter_state();assert state.keys()==parameters.keys()
        with torch.no_grad():
            for name,p in parameters.items():assert p.shape==state[name].shape;p.copy_(state[name])
        adapter.requires_grad_(False).eval()
        if spec['carrier']=='kv':policy.prefix=adapter
        loaded=time.monotonic()-start;runtime=build_server(a.site,a.site/'data')
        write(out/'runtime.json',{'rank':rank,'device':torch.cuda.get_device_name(rank),'model_load_seconds':loaded,
            'torch':torch.__version__,'transformers':__import__('transformers').__version__,
            'checkpoint_sha256':spec['checkpoint_sha256'],'checkpoint_step':47,'group':spec['group']})
        reference=json.loads((a.repo_dir/'replay-reference.json').read_text())
        for row in reference:
            episode=WebShopEpisode(a.site,a.site/'data',gate.manifest,row['task_id'],'train',runtime=runtime)
            states=[asdict(episode.current)]
            for action in row['actions']:states.append(asdict(episode.step(action)))
            assert json.loads(json.dumps(states))==row['first']
        write(out/'replay-check.json',{'passed':True})
        transfer=json.loads((a.repo_dir/'private-transfer.json').read_text())
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for identifier in spec['items'][rank::spec['gpus']]:
            gate.require(identifier,'dev')
            episode=WebShopEpisode(a.site,a.site/'data',gate.manifest,identifier,'dev',runtime=runtime)
            result=run_episode(episode,policy,False,101)
            result.update(group=spec['group'],checkpoint_step=47,checkpoint_sha256=spec['checkpoint_sha256'])
            file=out/(identifier+'.json');write(file,result)
            if identifier in transfer.get('episode_puts',{}):
                req=urllib.request.Request(transfer['episode_puts'][identifier],data=file.read_bytes(),method='PUT',headers={'Content-Type':'application/json'})
                try:
                    with opener.open(req,timeout=120) as response:assert response.status==200
                except Exception as error:
                    # The end-of-run archive remains authoritative if a live PUT fails.
                    write(out/(identifier+'-upload-error.json'),{'error':str(error)})
            print(json.dumps({'group':spec['group'],'task':identifier,'score':result['score']}),flush=True)
        write(out/'completed.json',{'passed':True})
    except Exception:write(out/'error.json',{'traceback':traceback.format_exc()});raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--site',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    spec=json.loads((a.repo_dir/'webshop-w2.json').read_text());a.output_dir.mkdir(parents=True,exist_ok=True)
    ctx=mp.get_context('spawn');workers=[ctx.Process(target=actor,args=(i,a,spec)) for i in range(spec['gpus'])]
    for child in workers:child.start()
    for child in workers:child.join()
    assert all(c.exitcode==0 for c in workers)
    write(a.output_dir/'completed.json',{'passed':True,'group':spec['group'],'items':len(spec['items'])})

if __name__=='__main__':main()
