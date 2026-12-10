"""Materialize immutable admitted R1 or M2 specs without loading a model."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--pool-manifest',type=Path,required=True);p.add_argument('--pool-sha256',required=True)
    p.add_argument('--parent-manifest',type=Path)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write
    from dormant_kv.benchmark_data import freeze_manifest
    from dormant_kv.benchmark_training import R1_GROUPS,validate_pools,logical_batches
    from dormant_kv.bfcl_admission import validate_base_binding
    gatefile=base/'data/bfcl_v4_mt/base-selection.json'
    if not a.pool_manifest.is_relative_to(base) or sha(a.pool_manifest)!=a.pool_sha256:
        raise PermissionError('Training preparation requires the exact frozen project pool')
    manifest=json.loads(a.pool_manifest.read_text())
    if manifest.get('admission_amendment'):
        gatefile=Path(manifest['base_selection']['path'])
        if not gatefile.is_relative_to(base) or sha(gatefile)!=manifest['base_selection']['sha256']:
            raise ValueError('Amended Thinking base selection changed')
    gate=json.loads(gatefile.read_text());gate_sha=sha(gatefile)
    amendment,epochs,r2_epochs=validate_base_binding(gate,manifest);round_id=manifest.get('round')
    if (not gate.get('passed') or round_id not in (1,2) or manifest.get('benchmark')!='bfcl'
            or manifest.get('all_requested_passes_complete') is not True
            or manifest.get('base_selection_sha256')!=gate_sha):
        raise PermissionError('Pool has not met the fixed training admission')
    pools={}
    for stream,entry in manifest['pools'].items():
        file=Path(entry['path'])
        if not file.is_relative_to(base) or sha(file)!=entry['sha256']:raise ValueError('Pool changed')
        pools[stream]=[json.loads(line) for line in file.read_text().splitlines() if line]
        if len(pools[stream])!=entry['rows']:raise ValueError('Pool count changed')
    validate_pools(pools,benchmark='bfcl',round_id=round_id,amendment=amendment,r1_through_pass=manifest.get('r1_through_pass'))
    parent=None
    if round_id==1:
        if set(pools)!={'wake_r1','dorm_r1'} or a.parent_manifest is not None:raise ValueError('R1 preparation cannot use later-round samples')
    else:
        if set(pools)!={'wake_r1','dorm_r1','wake_r2','dorm_r2'} or a.parent_manifest is None:
            raise PermissionError('M2 preparation needs all four streams and its fixed M1')
        if not a.parent_manifest.is_relative_to(base):raise ValueError('Parent escaped project disk')
        parent=json.loads(a.parent_manifest.read_text());checkpoint=Path(parent['checkpoint'])
        if (not checkpoint.is_relative_to(base) or checkpoint.name!='final.safetensors' or sha(checkpoint)!=parent['checkpoint_sha256']
                or parent.get('passed') is not True or parent.get('group')!='m1' or parent.get('final_checkpoint_only') is not True
                or parent.get('base_selection_sha256')!=gate_sha
                or parent.get('checkpoint_sha256')!=manifest.get('parent_artifact_sha256')
                or parent.get('pool_manifest_sha256')!=manifest.get('r1_pool_manifest_sha256')):
            raise PermissionError('M2 parent differs from the R2 collection parent or frozen R1 pool')
    directory=base/'training/bfcl'/a.pool_sha256[:16];directory.mkdir(parents=True,exist_ok=True)
    jobs={}
    for group in (R1_GROUPS if round_id==1 else ('m2',)):
        output=directory/group;specfile=directory/(group+'-spec.json')
        spec={'benchmark':'bfcl','group':group,'base_selection':{'path':str(gatefile),'sha256':gate_sha},
              'pool_manifest':{'path':str(a.pool_manifest),'sha256':a.pool_sha256},'output':str(output)}
        if parent:spec['parent']={'path':parent['checkpoint'],'sha256':parent['checkpoint_sha256']}
        fingerprint=freeze_manifest(specfile,spec)
        jobs[group]={'spec':str(specfile),'spec_sha256':fingerprint,'output':str(output),
                     'expected_updates':len(list(logical_batches(group,len(pools['wake_r1']),len(pools.get('wake_r2',[])),epochs=epochs if round_id==1 else r2_epochs)))}
    report={'passed':True,'benchmark':'bfcl','round':round_id,'base_selection_sha256':gate_sha,
            'pool_manifest':{'path':str(a.pool_manifest),'sha256':a.pool_sha256},
            'wake_rows':len(pools['wake_r1']),'dorm_rows':len(pools['dorm_r1']),'jobs':jobs,
            'playbook_manifest':str(a.pool_manifest.parent/'text-playbook/playbook-manifest.json'),
            'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'models_loaded':0}
    report.update(r1_epochs=epochs,base_selection={'path':str(gatefile),'sha256':gate_sha})
    if parent:report.update(r2_epochs=r2_epochs,r2_wake_rows=len(pools['wake_r2']),parent_checkpoint_sha256=parent['checkpoint_sha256'])
    freeze_manifest(directory/f'r{round_id}-job-plan.json',report)
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'training-plan-prepared.json',report)
    print(json.dumps({k:report[k] for k in ['passed','wake_rows','dorm_rows','models_loaded']}),flush=True)


if __name__=='__main__':main()
