"""Freeze the complete user protocol and untouched official game identities."""
import hashlib,json,random,subprocess,sys,tarfile,tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset

def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def prepare():
    from dormant_kv.alfworld_env import list_games
    path=RUN/'protocol.json'
    if path.exists():return json.loads(path.read_text())
    current=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();assert current=='6000047624e87b607bf351655671505ae180ccf6'
    definitions=json.loads((ROOT/'evidence/alfworld/closure_multiseed_playbook/evaluation-cohorts.json').read_text())
    assert definitions['valid_unseen']['sha256']=='77896e7c57386a18e65a6716824c9a5f738d01c4a87bac15ab5c87a35492675c'
    families=('Clean','Heat','Cool','PickTwo');train=[g for g in list_games(ROOT/'work/alfworld-assets/json_2.1.1','train') if g.family in families]
    rng=random.Random(101);by_family={f:sorted([g.task_id for g in train if g.family==f]) for f in families}
    for ids in by_family.values():rng.shuffle(ids);assert len(ids)>=192
    interleaved=[by_family[f][i] for i in range(192) for f in families];r1=interleaved[:512];r2=interleaved[512:768]
    assert len(set(r1))==512 and len(set(r2))==256 and not set(r1)&set(r2)
    for split,d in definitions.items():assert len(d['task_ids'])==92 and not (set(r1)|set(r2))&set(d['task_ids'])
    protocol={'source_commit':current,'hardware':'H20-141GB','torch':'2.6.0+cu124','transformers':'5.2.0','attention':'native CUDA SDPA','paid_API_calls':0,
        'models':{m:json.loads((RUN/(m+'-model-plan.json')).read_text()) for m in ('A','B')},
        'model_A_fallback':'HF Llama acquisition unavailable after bounded direct and default-network probes; use Qwen2.5-7B-Instruct as preauthorized',
        'eval':definitions,'train_r1_order':r1,'train_r2_order':r2,'train_baseline_gate':{'first_n':64,'stop_if_success_rate_gt':.85,'stop_if_success_rate_lt':.02},
        'round1':{'initial_tasks':256,'max_tasks':512,'expand_if_verified_flips_lt':160,'wake_min':160,'wake_max':200,
            'selection':'deterministic seed17 selection; choose largest multiple of4 up to200; never use dev signals',
            'dorm':'same selected successful rewind branches, skip reflected trigger step, admissible non-navigation continuation as existing anchor_rows; task/prompt dedup; no wake state overlap',
            'dorm_count':'exactly wake count','updates':'wake_count / 4 exactly one epoch'},
        'collection':{'seed':101,'thinking':False,'max_steps':50,'max_new_tokens':96,'environment_feedback':True,'max_depth':3,'max_branches':100,'max_solutions':3,'period':10,'sample_branches':False},
        'training':{'seed':17,'teacher':'frozen_bare','ema_alpha':0,'skip_tokens':0,'loss':'full completion forward KL','warmup_steps':4,'min_lr_ratio':.1,'gradient_clip':1.,'slots':32,'lora_rank':16,'lora_alpha':32,
            'KV_learning_rate':.002,'LoRA_learning_rate':.0001,'wake_seed_stride':8,'final_checkpoints_only':True,'logical_batch_unanchored':4,'logical_batch_dormant':8},
        'round2':{'initial_tasks':160,'max_tasks':256,'wake_min':60,'wake_max':96,'dorm_count':'exactly wake count','updates':'max(40,ceil(1.1*wake_count/2)), capped54',
            'batch':'2 wake_r2 + 2 wake_r1_replay + 2 dorm_r1 + 2 dorm_r2','learning_rate':.00075,'zero_FP32_delta_over_frozen_BF16_M1':True,
            'rollback':'float64 effective difference payload; restore final child to parent bitwise, exceptions keys=values=0'},
        'groups':['bare','unanchored-kv','m1','m2','unanchored-lora','dormant-lora'],
        'comparisons':[['m1','unanchored-kv'],['dormant-lora','unanchored-lora'],['m1','bare'],['m2','bare'],['m2','m1'],['m1','dormant-lora'],['m2','dormant-lora']],
        'statistics':{'bootstrap_resamples':20000,'bootstrap_seed':17,'CI':.95,'exact_McNemar':'two-sided','Holm':'7 overall tests per model and split'},
        'blind_test':'Bare unseen is collected once in Step1 and reused; no unseen feedback enters collection/training; remaining groups evaluated only at fixed final checkpoints',
        'historical_archives':'read only; no Qwen3-8B/WebShop mutation; forbidden Retail independent test is never accessed'}
    write(path,protocol);return protocol

def runtime_assets(protocol):
    with tempfile.TemporaryDirectory(dir='/private/tmp',prefix='trace-cross-source-') as temp:
        folder=Path(temp);source=folder/'source.tar'
        with source.open('wb') as f:subprocess.run(['git','archive',protocol['source_commit'],'src'],stdout=f,check=True)
        source_asset=asset(source,source.name)
        by_id={g.task_id:g for g in __import__('dormant_kv.alfworld_env',fromlist=['list_games']).list_games(ROOT/'work/alfworld-assets/json_2.1.1','train')}
        target=folder/'train-games.zip'
        with ZipFile(target,'w',ZIP_DEFLATED) as z:
            for identifier in protocol['train_r1_order']+protocol['train_r2_order']:
                for file in sorted(by_id[identifier].path.parent.iterdir()):
                    if file.is_file():z.write(file,'train/'+identifier+'/'+file.name)
        train_asset=asset(target,target.name)
    result={'cross/assets/source.tar':source_asset,'cross/assets/train-games.zip':train_asset}
    for name in ('cross_model_policy.py','cross_model_service.py','cross_model_client.py'):
        result['cross/runtime/'+name]=asset(ROOT/'scripts'/name,name)
    result['cross/assets/seen.zip']=asset(ROOT/'runs/alfworld/stage3b/eval-kv/w00/bundle/alfworld-games.zip','seen.zip')
    result['cross/assets/unseen.zip']=asset(ROOT/'runs/alfworld/valid_unseen_blind_eval/valid-unseen-games.zip','unseen.zip')
    write(RUN/'runtime-assets.json',result);return result

if __name__=='__main__':
    p=prepare();runtime_assets(p);print({'protocol_frozen':True,'R1_reserved':512,'R2_disjoint':256,'baseline_each_split':92,'source_commit':p['source_commit']})
