"""Materialize immutable R1 job specs from an admitted pool, without loading a model."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--pool-manifest',type=Path,required=True);p.add_argument('--pool-sha256',required=True)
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
    amendment,epochs,_=validate_base_binding(gate,manifest)
    if (not gate.get('passed') or manifest.get('round')!=1 or manifest.get('benchmark')!='bfcl'
            or manifest.get('all_requested_passes_complete') is not True
            or manifest.get('base_selection_sha256')!=gate_sha):
        raise PermissionError('R1 pool has not met the fixed training admission')
    pools={}
    for stream,entry in manifest['pools'].items():
        file=Path(entry['path'])
        if not file.is_relative_to(base) or sha(file)!=entry['sha256']:raise ValueError('Pool changed')
        pools[stream]=[json.loads(line) for line in file.read_text().splitlines() if line]
        if len(pools[stream])!=entry['rows']:raise ValueError('Pool count changed')
    validate_pools(pools,benchmark='bfcl',round_id=1,amendment=amendment,r1_through_pass=manifest.get('r1_through_pass'))
    if set(pools)!={'wake_r1','dorm_r1'}:raise ValueError('R1 preparation cannot use later-round samples')
    directory=base/'training/bfcl'/a.pool_sha256[:16];directory.mkdir(parents=True,exist_ok=True)
    jobs={}
    for group in R1_GROUPS:
        output=directory/group;specfile=directory/(group+'-spec.json')
        spec={'benchmark':'bfcl','group':group,'base_selection':{'path':str(gatefile),'sha256':gate_sha},
              'pool_manifest':{'path':str(a.pool_manifest),'sha256':a.pool_sha256},'output':str(output)}
        fingerprint=freeze_manifest(specfile,spec)
        jobs[group]={'spec':str(specfile),'spec_sha256':fingerprint,'output':str(output),
                     'expected_updates':len(list(logical_batches(group,len(pools['wake_r1']),epochs=epochs)))}
    report={'passed':True,'benchmark':'bfcl','round':1,'base_selection_sha256':gate_sha,
            'pool_manifest':{'path':str(a.pool_manifest),'sha256':a.pool_sha256},
            'wake_rows':len(pools['wake_r1']),'dorm_rows':len(pools['dorm_r1']),'jobs':jobs,
            'playbook_manifest':str(a.pool_manifest.parent/'text-playbook/playbook-manifest.json'),
            'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'models_loaded':0}
    report.update(r1_epochs=epochs,base_selection={'path':str(gatefile),'sha256':gate_sha})
    freeze_manifest(directory/'r1-job-plan.json',report)
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'training-plan-prepared.json',report)
    print(json.dumps({k:report[k] for k in ['passed','wake_rows','dorm_rows','models_loaded']}),flush=True)


if __name__=='__main__':main()
