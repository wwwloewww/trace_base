"""User-authorized A-only R1 expansion; preserve the original R2 reservation."""
import hashlib,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def plan_cohorts(protocol,games):
    reserved=list(protocol['train_r2_order']);original=list(protocol['train_r1_order'])
    assert len(reserved)>=256 and len(set(reserved))==len(reserved)
    assert len(set(original))==len(original) and not set(original)&set(reserved)
    evaluation=set().union(*(set(v['task_ids']) for v in protocol['eval'].values()))
    assert not (set(original)|set(reserved))&evaluation
    families=('Clean','Heat','Cool','PickTwo');by_family={f:[] for f in families}
    for game in games:
        if game.family in by_family and game.task_id not in set(original)|set(reserved)|evaluation:
            by_family[game.family].append(game.task_id)
    rng=random.Random(101)
    for values in by_family.values():values.sort();rng.shuffle(values)
    extra=[by_family[f][i] for i in range(max(map(len,by_family.values()))) for f in families if i<len(by_family[f])]
    order=original+extra
    assert len(set(order))==len(order) and not set(order)&(set(reserved)|evaluation)
    return {'model':'A','enabled':True,'authorization':'2026-12-07 user: exhaust remaining official four-family train; target160; accept100..159 only after exhaustion',
        'original_R1_count':len(original),'extra_R1_count':len(extra),'all_R1_count':len(order),'train_r1_order':order,'extra_train_order':extra,
        'train_r2_reserved_task_ids':reserved,'R2_reserved_count':len(reserved),'R1_R2_overlap':0,'train_eval_overlap':0,
        'target_flips':160,'exhausted_minimum':100,'max_selected_wake':200,'seed':101,'scientific_collection_parameters_changed':False}

def extension(model,protocol=None):
    path=RUN/(model+'-r1-extension.json')
    if not path.exists():return None
    value=read(path);assert model=='A' and value['model']==model and value['enabled']
    frozen=RUN/'A-r1-extension-frozen.json'
    assert sha(frozen)==value['frozen_protocol_asset']['sha256']
    assert {k:v for k,v in value.items() if k!='frozen_protocol_asset'}==read(frozen)
    if protocol is not None:
        assert value['train_r2_reserved_task_ids']==protocol['train_r2_order']
        assert value['train_r1_order'][:512]==protocol['train_r1_order']
        evaluation=set().union(*(set(v['task_ids']) for v in protocol['eval'].values()))
        assert len(value['train_r2_reserved_task_ids'])>=256
        assert not set(value['train_r1_order'])&(set(value['train_r2_reserved_task_ids'])|evaluation)
    return value

def selection_count(count,*,exhausted=False,authorized=False):
    if count>=160:return min(count,200)//4*4,False
    if authorized and exhausted and 100<=count<160:return count,True
    return None,False

def prepare():
    from zipfile import ZipFile,ZIP_DEFLATED
    from dormant_kv.alfworld_env import list_games
    from cross_model_control import asset
    file=RUN/'A-r1-extension.json'
    if file.exists():return extension('A',read(RUN/'protocol.json'))
    protocol=read(RUN/'protocol.json');games=list_games(ROOT/'work/alfworld-assets/json_2.1.1','train');value=plan_cohorts(protocol,games)
    by_id={g.task_id:g for g in games};archive=RUN/'A-extra-train-games.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for identifier in value['extra_train_order']:
            for entry in sorted(by_id[identifier].path.parent.iterdir()):
                if entry.is_file():z.write(entry,'train/'+identifier+'/'+entry.name)
    value['games_asset']=asset(archive,archive.name)
    # Freeze and archive the complete reservation before any expanded rollout.
    frozen=RUN/'A-r1-extension-frozen.json';frozen.write_text(json.dumps(value,indent=2)+'\n')
    frozen_asset=asset(frozen,frozen.name);value['frozen_protocol_asset']=frozen_asset
    file.write_text(json.dumps(value,indent=2)+'\n')
    evidence=ROOT/'evidence/alfworld/cross_model/A-r1-expansion-protocol.json'
    evidence.write_text(json.dumps({k:v for k,v in value.items() if k not in ('train_r1_order','extra_train_order','train_r2_reserved_task_ids')},indent=2)+'\n')
    return value

if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'src'));v=prepare();print(json.dumps({k:v[k] for k in ('model','original_R1_count','extra_R1_count','all_R1_count','R2_reserved_count','R1_R2_overlap','train_eval_overlap')}))
