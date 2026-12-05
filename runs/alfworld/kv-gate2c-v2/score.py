import json,sys
from pathlib import Path
from statistics import mean,quantiles

sys.path.insert(0,str(Path('scripts').resolve()))
from summarize_alfworld_checkpoint import FAMILIES,read_results
from summarize_alfworld_baseline import group_metrics
from trace_base.evaluation import diagnostic_binary_summary
from dormant_kv.alfworld_env import list_games

root=Path(__file__).parent; parent=root.parent; previous=parent/'kv-gate1b-final'
expected={g.task_id:g.family for g in list_games(Path('work/alfworld-assets/json_2.1.1'),'valid_seen') if g.family in FAMILIES}
groups={f:{k:v for k,v in expected.items() if v==f} for f in FAMILIES}
assert len(expected)==92
runtime='2.10.0+rocm7.2.0.gitb6ee5fde 7.2.26015 5.2.0'

def read(folder,games,shards,fams=FAMILIES,key='kv_sha256'):
    usable=[p for p in folder.glob('w*/plan.json') if (p.parent/'retrieved/output/runtime-version.txt').is_file()];assert len(usable)==shards,folder
    for p in usable:
        runtimefile=p.parent/'retrieved/output/runtime-version.txt';assert runtimefile.read_text().strip()==runtime
        if folder.parent==root:
            spec=json.loads(p.read_text());assert spec['dependencies_sha256']=='e5bb47db833f5eff6c8c11031ded7e49a97728460374124face7cb583c9b4548'
            status=json.loads((p.parent/'status.json').read_text()); boot=json.loads((runtimefile.parent/'bootstrap-status.json').read_text());assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id'] and status['exit_code']==boot['exit_code']==0
    return read_results(folder,games,families=fams,adapter_key=key)

bare,identity=read(parent/'bare-gate1-v1',expected,46,key='lora_sha256')
naive,n=read(parent/'kv-gate2a/eval-concat',expected,46)
shared,s=read(parent/'kv-gate2ba/eval-shared',expected,46)
sf,c=read(parent/'kv-gate2bb/eval-sf-concat',expected,46)
init,i=read(previous/'eval-init',expected,46)
v1,v=read(parent/'kv-gate2c/eval-full',expected,46,key='fusion_sha256')
assert all(x[:3]==identity[:3] for x in (n,s,c,i,v))
oracle={}
for f,games in groups.items():
    rows,ident=read(previous/f'eval-{f.lower()}',games,{'Clean':13,'Heat':8,'Cool':13,'PickTwo':12}[f],[f]);assert ident[:3]==identity[:3];oracle.update(rows)
assert [sum(r['success'] for r in x.values()) for x in (bare,naive,shared,sf,v1,oracle)]==[13,19,28,28,16,38]
replay={}; hashes={}
for phase in ('full','hot'):
    folder=root/f'eval-{phase}'; rows,ident=read(folder,expected,46,key='fusion_sha256')
    asset=json.loads((folder/'fusion-asset.json').read_text()); assert ident[:3]==identity[:3] and ident[3]==asset['sha256']
    for row in rows.values():
        for turn in row['turns']:
            assert turn['fusion_slots']==32 and set(turn['fusion_weights'])==set(asset['mounted'])
            assert abs(sum(turn['fusion_weights'].values())+turn['fusion_null_weight']-1)<1e-6
            if turn['fusion_null_weight']==1:
                assert not any(turn['fusion_weights'].values()) and turn['fusion_exact_init']
    replay[phase]=rows;hashes[phase]=ident[3]


def pair(ref,cand,tasks):
    ordered=sorted(tasks)
    def scores(d):
        return [{'task_id':t,'episode_seed':d[t]['seed'],'score':int(d[t]['success'])} for t in ordered]
    for t in ordered:assert ref[t]['turns'][0]['state']==cand[t]['turns'][0]['state']
    p=diagnostic_binary_summary(scores(ref),scores(cand),ordered,[identity[2]],resamples=20_000)
    return {'reference':group_metrics([ref[t] for t in ordered]),'candidate':group_metrics([cand[t] for t in ordered]),
            'paired':{k:v for k,v in p.items() if not k.startswith('replicate_')}}


def measure(rows,tasks):
    per_game=[rows[t]['turns'] for t in tasks]; turns=[turn for ep in per_game for turn in ep]
    weights={k:mean(mean(v['fusion_weights'].get(k,0.) for v in ep) for ep in per_game) for k in FAMILIES}
    weights['null']=mean(mean(v['fusion_null_weight'] for v in ep) for ep in per_game)
    assert abs(sum(weights.values())-1)<1e-6
    times=[t['extra_forward_seconds']*1000 for t in turns]; q=quantiles(times,n=100)
    return {'episodes':len(tasks),'turns':len(turns),'weights_equal_per_episode':weights,
            'null_ge_80_turn_fraction':mean(t['fusion_null_weight']>=.80 for t in turns),
            'exact_init_turn_fraction':mean(t['fusion_exact_init'] for t in turns),
            'all_inactive_turn_fraction':mean(t['fusion_null_weight']==1 for t in turns),
            'cache_relative_delta_mean':mean(t['fusion_relative_delta_l2'] for t in turns),
            'extra_forward_ms':{'mean':mean(times),'p50':q[49],'p95':q[94]}}

scope={'overall':expected,**groups}; hot_scope={**scope,'remaining_76':{k:v for k,v in expected.items() if v!='Heat'}}
refs={'bare':bare,'naive_concat':naive,'shared_sink':shared,'sink_frozen':sf,'gate2c_v1':v1,'oracle':oracle}
result={'seed':identity[2],'model_revision':identity[0],'data_zip_sha256':identity[1],'fusion_sha256':hashes,
        'full':{f:{label:pair(d,replay['full'],tasks) for label,d in refs.items()} for f,tasks in scope.items()},
        'hot':{f:pair(replay['full'],replay['hot'],tasks) for f,tasks in hot_scope.items()},
        'hot_heat_vs_init':pair(init,replay['hot'],groups['Heat']),
        'hot_heat_vs_bare':pair(bare,replay['hot'],groups['Heat']),
        'telemetry':{phase:{f:measure(rows,tasks) for f,tasks in hot_scope.items()} for phase,rows in replay.items()}}
(root/'paired-summary.json').write_text(json.dumps(result,indent=2)+'\n')
for f,v in result['full'].items():
    result2=result['hot'][f];print(f,'full/hot',v['bare']['candidate']['successes'],result2['candidate']['successes'],v['bare']['paired']['episodes'])
    print('full paired', {k:(x['paired']['wins'],x['paired']['losses'],x['paired']['delta'],x['paired']['paired_task_ci95'],x['paired']['mcnemar_exact_two_sided_p']) for k,x in v.items()})
for phase,v in result['telemetry'].items():
    for f,x in v.items():print(phase,f,x)
