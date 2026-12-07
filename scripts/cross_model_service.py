"""Resident native CUDA actor; all benchmark operations use frozen local assets."""
import argparse,copy,hashlib,json,os,sys,time,traceback
from pathlib import Path

def write(p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--preflight-output',type=Path,required=True);a=p.parse_args()
    root=a.root;sys.path[:0]=[str(root/'source/src'),str(root/'runtime'),'/workspace/trace-base-closure-cuda/alfworld-python','/workspace/trace-base-closure-cuda/frozen/thirdparty']
    os.environ.update(ALFWORLD_DATA=str(root/'games'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    from cross_model_temp import prepare_temporary_storage
    prepare_temporary_storage(a.model)
    import torch
    from cross_model_policy import build_policy,preflight
    from dormant_kv.baseline import run_episode
    from dormant_kv.alfworld_env import list_games
    import dormant_kv.counterfactual as cf
    from trace_base.kv_prefix import FrozenKVPrefix
    from trace_base.lora import FrozenLoRA
    from safetensors.torch import load_file
    torch.set_num_threads(2);model_dir=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207')/a.model
    policy=build_policy(model_dir);probe=preflight(policy)
    if a.model=='A':assert not probe['qk_norm'] and probe['kv_parameters'] in (917504,2097152)
    else:assert probe['model_type']=='qwen3' and probe['kv_parameters']==2621440
    write(a.preflight_output/'preflight.json',probe)
    service=root/('service-'+a.model);(service/'requests').mkdir(parents=True,exist_ok=True);(service/'results').mkdir(exist_ok=True)
    write(service/'ready.json',{'pid':os.getpid(),**probe});native_layers=policy.model.model.layers
    def mount(spec):
        policy.model.model.layers=native_layers;policy.prefix=None
        if spec.get('carrier','bare')=='kv':
            state=load_file(spec['checkpoint']);adapter=FrozenKVPrefix(policy.model,slots=32,seed=17)
            with torch.no_grad():
                for k,v in adapter.adapter_state().items():v.copy_(state[k])
            policy.prefix=adapter
        elif spec.get('carrier','bare')=='lora':
            raise NotImplementedError('LoRA inference mount is added with the fixed training worker')
        else:assert spec.get('carrier','bare')=='bare'
    while True:
        for request in sorted((service/'requests').glob('*.json')):
            result=service/'results'/request.name
            if result.exists():continue
            spec=json.loads(request.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
            try:
                mount(spec);games={g.task_id:g for g in list_games(root/'games',spec['split'])};assert set(spec['items'])<=set(games)
                for index,identifier in enumerate(spec['items']):
                    file=out/(hashlib.sha256(identifier.encode()).hexdigest()+'.json')
                    if file.exists():continue
                    if spec['operation']=='eval':
                        with torch.inference_mode():row=run_episode(games[identifier],policy,False,101,50,environment_feedback=True)
                    elif spec['operation']=='collect':
                        original=cf.run_episode;counter=[0]
                        def measured(*args,**kwargs):
                            counter[0]+=1;write(out/'progress.json',{'completed':index,'expected':len(spec['items']),'task_hash':file.stem,'branch':counter[0]})
                            return original(*args,**kwargs)
                        cf.run_episode=measured
                        try:row=cf.collect_flips(games[identifier],policy,False,101,max_depth=3,max_branches=100,max_solutions=3,period=10,sample_branches=False)
                        finally:cf.run_episode=original
                    else:raise ValueError('Unsupported frozen operation')
                    row.update(model=a.model,model_revision=spec['model_revision'],carrier=spec.get('carrier','bare'),checkpoint_sha256=spec.get('checkpoint_sha256'),hardware=probe['device'])
                    write(file,row);write(out/'progress.json',{'completed':index+1,'expected':len(spec['items'])})
                write(out/'completed.json',{'passed':True,'items':len(spec['items']),'model':a.model,'hardware':probe['device']});write(result,{'passed':True})
            except Exception:
                write(out/'error.json',{'traceback':traceback.format_exc()});write(result,{'passed':False})
        time.sleep(.2)

if __name__=='__main__':main()
