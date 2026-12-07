"""Fixed final-checkpoint evaluation; model loaded once per immutable shard."""
import argparse,hashlib,json,os,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    root=a.root;sys.path[:0]=[str(root/'source/src'),str(root/'runtime'),'/workspace/trace-base-closure-cuda/alfworld-python','/workspace/trace-base-closure-cuda/frozen/thirdparty'];os.environ['ALFWORLD_DATA']=str(root/'games')
    from cross_model_policy import build_policy
    from dormant_kv.baseline import run_episode
    from dormant_kv.alfworld_env import list_games
    from trace_base.kv_prefix import FrozenKVPrefix
    from trace_base.lora import FrozenLoRA
    from safetensors.torch import load_file
    import torch
    spec=json.loads(a.spec.read_text());out=Path(os.environ['TRACE_JOB_OUTPUT']);torch.set_num_threads(2)
    policy=build_policy(Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207')/spec['model'])
    file=root/spec['checkpoint']['path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==spec['checkpoint']['sha256'];state=load_file(file)
    if spec['carrier']=='kv':
        adapter=FrozenKVPrefix(policy.model,slots=32,seed=17);policy.prefix=adapter
    else:adapter=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17)
    params=adapter.adapter_state();assert state.keys()==params.keys()
    with torch.no_grad():
        for k,v in params.items():assert v.shape==state[k].shape;v.copy_(state[k])
    policy.model.requires_grad_(False).eval();games={g.task_id:g for g in list_games(root/'games',spec['split'])}
    assert len(spec['items'])==len(set(spec['items'])) and set(spec['items'])<=set(games)
    for index,identifier in enumerate(spec['items']):
        with torch.inference_mode():row=run_episode(games[identifier],policy,False,101,50,environment_feedback=True)
        row.update(model=spec['model'],model_revision=spec['model_revision'],group=spec['group'],split=spec['split'],checkpoint_sha256=spec['checkpoint']['sha256'],hardware=torch.cuda.get_device_name(0))
        (out/(hashlib.sha256(identifier.encode()).hexdigest()+'.json')).write_text(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps({'completed':index+1,'expected':len(spec['items'])}),flush=True)
    (out/'completed.json').write_text(json.dumps({'passed':True,'items':len(spec['items']),'checkpoint_sha256':spec['checkpoint']['sha256'],'hardware':torch.cuda.get_device_name(0)})+'\n')

if __name__=='__main__':main()
