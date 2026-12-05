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
    expected={(pool,lam,t,b) for pool in ('full','head64_tail1_full','head48')
              for lam in (.05,.2,1.,5.) for t in (.55,.65,.75,.85) for b in (.2,.5,1.)}
    assert len(grid)==144 and {(r['pooling'],r['regularizer'],r['threshold'],r['beta']) for r in grid}==expected
    assert results['exact_init_empty_verified'] and results['exact_checkpoint_singleton_verified']
    assert set(results['fit_diagnostics'])=={'full','head64_tail1_full','head48'}
    for pool, fits in results['fit_diagnostics'].items():
        assert set(fits)==set(FAMILIES)
        assert sum(f['held_out_tasks'] for f in fits.values())==94
        assert sum(f['fits'] for f in fits.values())== (94+4)*4
        assert all(f['max_gradient']<1e-6 and f['excluded_background_entries']==0 for f in fits.values())
    for config in grid:
        families=config['families']
        assert set(families)==set(FAMILIES)
        total=0
        for f,row in families.items():
            assert row['states']==plan['cohorts'][f]['count']
            total+=row['states']
            assert abs(sum(row['mean_weights'].values())+row['null_weight']-1)<1e-6
            assert row['removed_exact_init_on_empty_fraction']==row['removed_null_weight']==row['removed_null_only_fraction']
            assert abs(row['removed_null_only_fraction']-row['removed_empty_count']/row['states'])<1e-12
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
        raise SystemExit('Gate 2C-v3 LOTO did not pass; evaluation preparation is blocked.')
    return results, file
