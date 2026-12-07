"""Resident final-checkpoint evaluator; one model load per retained GPU/model."""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pending');temporary.write_text(json.dumps(value,ensure_ascii=False)+'\n');temporary.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);a=p.parse_args()
    root=a.root;sys.path[:0]=[str(root/'source/src'),str(root/'runtime'),'/workspace/trace-base-closure-cuda/alfworld-python','/workspace/trace-base-closure-cuda/frozen/thirdparty']
    os.environ.update(ALFWORLD_DATA=str(root/'games'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    from cross_model_temp import prepare_temporary_storage
    prepare_temporary_storage(a.model)
    import torch
    from cross_model_policy import build_policy
    from dormant_kv.baseline import run_episode
    from dormant_kv.alfworld_env import list_games
    from trace_base.kv_prefix import FrozenKVPrefix
    from trace_base.lora import FrozenLoRA
    from safetensors.torch import load_file
    torch.set_num_threads(2);policy=build_policy(Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207')/a.model)
    assert 'H20' in torch.cuda.get_device_name(0) and torch.__version__=='2.6.0+cu124'
    service=root/('final-service-'+a.model);(service/'requests').mkdir(parents=True,exist_ok=True);(service/'results').mkdir(exist_ok=True)
    native_layers=policy.model.model.layers;previous_bases={};adapter=None
    write(service/'ready.json',{'pid':os.getpid(),'model':a.model,'model_loads':1,'hardware':torch.cuda.get_device_name(0)})
    while True:
        for request in sorted((service/'requests').glob('*.json')):
            result=service/'results'/request.name
            if result.exists():continue
            spec=json.loads(request.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
            try:
                policy.model.model.layers=native_layers;policy.prefix=None
                for name,base in previous_bases.items():
                    parent,attribute=name.rsplit('.',1);setattr(policy.model.get_submodule(parent),attribute,base)
                previous_bases={};adapter=None;torch.cuda.empty_cache()
                checkpoint=Path(spec['checkpoint']['absolute_path'])
                assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==spec['checkpoint']['sha256']
                state=load_file(checkpoint)
                if spec['carrier']=='kv':
                    adapter=FrozenKVPrefix(policy.model,slots=32,seed=17);policy.prefix=adapter
                else:
                    assert spec['carrier']=='lora';adapter=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17)
                    previous_bases={name:policy.model.get_submodule(name).base for name in adapter.adapted_names}
                params=adapter.adapter_state();assert state.keys()==params.keys()
                with torch.no_grad():
                    for key,value in params.items():assert value.shape==state[key].shape;value.copy_(state[key])
                policy.model.requires_grad_(False).eval();games={g.task_id:g for g in list_games(root/'games',spec['split'])}
                assert len(spec['items'])==len(set(spec['items'])) and set(spec['items'])<=games.keys()
                for index,identifier in enumerate(spec['items']):
                    file=out/(hashlib.sha256(identifier.encode()).hexdigest()+'.json')
                    if not file.exists():
                        with torch.inference_mode():row=run_episode(games[identifier],policy,False,101,50,environment_feedback=True)
                        row.update(model=a.model,model_revision=spec['model_revision'],group=spec['group'],split=spec['split'],checkpoint_sha256=spec['checkpoint']['sha256'],hardware=torch.cuda.get_device_name(0))
                        write(file,row)
                    write(out/'progress.json',{'completed':index+1,'expected':len(spec['items'])})
                write(out/'completed.json',{'passed':True,'items':len(spec['items']),'checkpoint_sha256':spec['checkpoint']['sha256'],'model_loads':1,'hardware':torch.cuda.get_device_name(0)})
                write(result,{'passed':True})
            except Exception:
                write(out/'error.json',{'traceback':traceback.format_exc()});write(result,{'passed':False})
        time.sleep(.2)

if __name__=='__main__':main()
