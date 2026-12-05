"""Validate the completed train-only evidence before any evaluation work."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).parent
FAMILIES = ('Clean','Cool','Heat','PickTwo')


def read(path):
    return json.loads(path.read_text())


def validated():
    worker = ROOT/'calibration/w00'
    plan, status = read(worker/'plan.json'), read(worker/'status.json')
    out = worker/'retrieved/output'
    boot = read(out/'bootstrap-status.json')
    assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
    assert status['exit_code']==boot['exit_code']==0
    file = out/'smoke/calibration.json'
    results = read(file)
    assert results['split']==plan['split']=='train' and results['holdout_unit']=='task_id'
    assert results['visible_gpus']==plan['gpus']==1 and 'MI308X' in results['device']
    assert results['positive_count']==182 and results['positive_unique_tasks']==94 and results['background_count']==256
    assert all(results['inputs'][key]==plan[key] for key in
               ('background_sha256','initial_sha256','cohorts','background_ids','positive_task_ids'))
    grid=results['candidates']
    expected={(p,r,q,a,b) for p in ('full','head32_plus_full') for r in (.05,.1,.2)
              for q,a in ((.8,.55),(.85,.55),(.85,.6),(.9,.6)) for b in (.01,.02)}
    assert len(grid)==48 and {(r['pooling'],r['ridge'],r['q_bg'],r['alpha'],r['beta']) for r in grid}==expected
    for config in grid:
        families=config['families']
        assert set(families)==set(FAMILIES)
        total=0
        for f,row in families.items():
            assert row['states']==plan['cohorts'][f]['count']
            total+=row['states']
            assert abs(sum(row['mean_weights'].values())+row['null_weight']-1)<1e-6
            assert row['removed_exact_init_fraction']+1e-7>=row['removed_null_only_fraction']
            assert row['removed_null_weight']+1e-7>=row['removed_null_only_fraction']
            t=config['thresholds'][f]
            assert t['threshold']==max(t['background_quantile'],t['positive_floor'])
        assert total==182
        target=min(row['mean_weights'][f] for f,row in families.items())
        off=max(w for f,row in families.items() for m,w in row['mean_weights'].items() if m!=f)
        null=min(row['removed_null_weight'] for row in families.values())
        assert (target,off,null)==tuple(config[k] for k in ('min_target','max_off','min_removed_null'))
        assert config['targets_met']==(target>=.8 and off<.05 and null>=.8)
    passing=[r for r in grid if r['targets_met']]
    assert results['targets_met']==bool(passing)
    expected_lock=min(passing,key=lambda r:(-r['min_target'],r['max_off'],-r['min_removed_null']),default=None)
    assert results['locked']==expected_lock
    if passing:
        assert set(results['artifact_sha256'])=={'full','hot'}
        for phase,sha in results['artifact_sha256'].items():
            assert hashlib.sha256((out/'smoke'/f'fusion-{phase}.safetensors').read_bytes()).hexdigest()==sha
    else:
        assert results['artifact_sha256']=={} and not list((out/'smoke').glob('*.safetensors'))
    return results, file


def require_passing():
    results, file=validated()
    if not results['targets_met']:
        raise SystemExit('Gate 2C-v2 LOTO did not pass; evaluation preparation is blocked.')
    return results, file
