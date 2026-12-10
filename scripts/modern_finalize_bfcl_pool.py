"""Audit complete train-only seed passes; freeze admitted R1 pools or gate the next pass."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path


def completed_status(scope,number,identifier,*,role,revision):
    """Recover only a missing index from its already-completed case, never sample."""
    file=scope/'status'/f'pass{number}'/(identifier+'.json')
    if file.exists():return json.loads(file.read_text()),None
    candidates=list((scope/f'pass{number}').glob(f'shard*-of-*/{identifier}/completed.json'))
    if not candidates:return None,None
    if len(candidates)!=1:raise ValueError('Ambiguous completed case for a missing status index')
    source=candidates[0];data=source.read_bytes();record=json.loads(data)
    if (record.get('task_id')!=identifier or record.get('source_split')!=role
            or record.get('model_revision')!=revision or record.get('reflection_pass')!=number):
        raise ValueError('Completed case cannot restore an index with a different identity')
    from modern_collect_bfcl import write
    write(file,record)
    if json.loads(file.read_text())!=record:raise OSError('Restored status index did not read back identically')
    return record,{'task_id':identifier,'reflection_pass':number,
                   'completed_case_sha256':hashlib.sha256(data).hexdigest(),'model_calls':0}


def main():
    p=argparse.ArgumentParser();p.add_argument('--prerequisites',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True);p.add_argument('--through-pass',type=int,choices=[0,1,2],required=True)
    p.add_argument('--round',dest='round_id',type=int,choices=[1,2],default=1)
    p.add_argument('--parent-manifest',type=Path);p.add_argument('--r1-pool-manifest',type=Path)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write,archive_chunk
    from dormant_kv.benchmark_data import freeze_manifest,canonical
    from dormant_kv.benchmark_pools import balanced_dorm
    from dormant_kv.benchmark_training import validate_pools
    from dormant_kv.bfcl_admission import validate_amendment,validate_base_binding,r2_minimum
    gate=json.loads(a.prerequisites.read_text());gate_sha=sha(a.prerequisites)
    manifest_file=base/'data/bfcl_v4_mt/bfcl_v4_mt_split.json'
    amendment=gate.get('admission_amendment')
    if amendment:
        validate_amendment(amendment,split_sha=gate['split_sha256'])
        if a.round_id!=2:raise PermissionError('Main-four R1 uses its dedicated audited collection namespace')
        manifest_file=Path(gate['split_manifest'])
    if sha(manifest_file)!=gate['split_sha256']:raise ValueError('Frozen split changed')
    role='train_r1' if a.round_id==1 else 'train_r2'
    manifest=json.loads(manifest_file.read_text());ids={r['id'] for r in manifest['roles'][role]}
    if len(ids)!=((320 if a.round_id==1 else 160) if amendment else (400 if a.round_id==1 else 200)):
        raise ValueError('Unexpected frozen training cohort')
    scope=base/'results'/f'bfcl_r{a.round_id}'/gate['model_revision']/gate_sha[:16];parent=None;r1_manifest=None
    if a.round_id==2:
        if a.through_pass or a.parent_manifest is None or a.r1_pool_manifest is None:
            raise PermissionError('R2 finalization requires its fixed M1 and R1 pool, with no unapproved extra seed passes')
        parent=json.loads(a.parent_manifest.read_text())
        if (parent.get('group')!='m1' or parent.get('passed') is not True or parent.get('final_checkpoint_only') is not True
                or parent.get('base_selection_sha256')!=gate_sha or sha(Path(parent['checkpoint']))!=parent['checkpoint_sha256']
                or sha(a.r1_pool_manifest)!=parent['pool_manifest_sha256']):raise ValueError('R2 parent/pool identity mismatch')
        r1_manifest=json.loads(a.r1_pool_manifest.read_text());scope=scope/parent['checkpoint_sha256'][:16]
        validate_base_binding(gate,r1_manifest)
    pending=set(ids);all_records=[];successful={};missing=[];recovered=[]
    for number in range(a.through_pass+1):
        expected=set(pending)
        for identifier in sorted(expected):
            record,repair=completed_status(scope,number,identifier,role=role,revision=gate['model_revision'])
            if record is None:missing.append({'pass':number,'task_id':identifier});continue
            if repair:recovered.append(repair)
            if (record['task_id']!=identifier or record['source_split']!=role
                    or record['model_revision']!=gate['model_revision'] or record['reflection_pass']!=number):
                raise ValueError('Collection identity/protocol mismatch')
            if parent and record.get('parent_artifact_sha256')!=parent['checkpoint_sha256']:raise ValueError('R2 used a different parent')
            all_records.append(record)
            if record['root_success'] or record['strict_flip']:pending.discard(identifier)
            if record['strict_flip']:
                candidates=list((scope/f'pass{number}').glob(f'shard*-of-*/{identifier}/pool-candidates.json'))
                if len(candidates)!=1:raise ValueError('Ambiguous successful branch candidates')
                successful[identifier]=json.loads(candidates[0].read_text())
        if missing:break
    output=Path(os.environ['TRACE_JOB_OUTPUT'])
    summary={'all_requested_passes_complete':not missing,'through_pass':a.through_pass,
        'round':a.round_id,'source_role':role,'original_training_tasks':len(ids),'task_seed_cases_completed':len(all_records),'missing_cases':len(missing),
        'strict_flipped_tasks':len(successful),'remaining_failed_tasks':len(pending),
        'base_selection_sha256':gate_sha,'split_sha256':gate['split_sha256'],
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,
        'status_indices_rebuilt_from_completed_cases':recovered}
    if amendment:summary['admission_amendment']=amendment
    def emit():
        if a.round_id==2 and summary['all_requested_passes_complete']:
            fingerprint=hashlib.sha256(canonical(summary)).hexdigest()
            persistent=scope/'audit-reports'/('pool-audit-'+fingerprint+'.json')
            if freeze_manifest(persistent,summary)!=fingerprint:raise ValueError('Persistent audit identity changed')
            summary['persistent_audit']={'path':str(persistent),'sha256':fingerprint}
        write(output/'pool-audit.json',summary)
    if missing:
        summary['status']='collection_running';emit();return
    wake=[];dorm=[]
    for result in successful.values():wake.extend(result['wake']);dorm.extend(result['dorm'])
    def unique(rows):
        values={}
        for r in rows:
            if r['task_id'] not in ids or r['source_split']!=role:raise ValueError('Candidate outside its frozen training role')
            if parent and r.get('parent_artifact_sha256')!=parent['checkpoint_sha256']:raise ValueError('R2 candidate belongs to a different parent')
            values.setdefault((r['task_id'],r['prompt_sha256']),r)
        return sorted(values.values(),key=lambda r:hashlib.sha256(f"17:{r['task_id']}:{r['prompt_sha256']}".encode()).hexdigest())
    wake=unique(wake);dorm=unique(dorm)
    summary.update(unique_wake_candidates=len(wake),unique_dorm_candidates=len(dorm),
                   dorm_candidate_classes=dict(Counter(r['action_class'] for r in dorm)))
    coverage=None
    if parent:
        coverage_file=scope/'r2-collection-coverage.json'
        coverage={'round':2,'source_role':role,'tasks':len(ids),'strict_r2_wake_count':len(wake),
            'parent_artifact_sha256':parent['checkpoint_sha256'],'base_selection_sha256':gate_sha,
            'status_sha256':{identifier:sha(scope/'status/pass0'/(identifier+'.json')) for identifier in sorted(ids)},
            'test_tasks_read':0,'dev_tasks_read':0}
        coverage_sha=freeze_manifest(coverage_file,coverage)
        summary.update(collection_receipt_sha256=coverage_sha,parent_artifact_sha256=parent['checkpoint_sha256'])
        if len(wake)<r2_minimum('bfcl',amendment=amendment,split_sha=gate['split_sha256']):
            summary.update(status='m2_predefined_skip',strict_r2_wake_count=len(wake))
            summary['archive']=archive_chunk(scope,[coverage_file],scope/'r2-coverage.tar.gz',json.loads(os.environ['MODERN_POOL_ARCHIVE']))
            emit();print(json.dumps(summary),flush=True);return
    admitted=None
    lower=160 if a.round_id==1 else r2_minimum('bfcl',amendment=amendment,split_sha=gate['split_sha256'])
    upper=min(240,len(wake)) if a.round_id==1 else len(wake)
    for count in range(upper,lower-1,-1):
        try:selected_dorm=balanced_dorm(wake[:count],dorm)
        except ValueError:continue
        admitted={f'wake_r{a.round_id}':wake[:count],f'dorm_r{a.round_id}':selected_dorm};break
    if admitted is None:
        summary['training_pool_target_unmet']=True
        if a.round_id==2:
            summary['status']='r2_dorm_coverage_insufficient'
            summary['archive']=archive_chunk(scope,[coverage_file],scope/'r2-unadmitted-coverage.tar.gz',
                json.loads(os.environ['MODERN_POOL_ARCHIVE']))
        elif a.through_pass<2:
            proof={'previous_full_scan_complete':True,'training_pool_target_unmet':True,
                'approved_reflection_pass':a.through_pass+1,'base_selection_sha256':gate_sha,
                'source':'preauthorized goal: up to two extra seeds after a complete initial scan',
                'remaining_failed_tasks':len(pending),'strict_flipped_tasks':len(successful)}
            destination=scope/f'pass{a.through_pass+1}-proof.json';write(destination,proof)
            summary.update(status='additional_seed_pass_required',next_pass_proof=str(destination))
        else:summary['status']='three_passes_exhausted_target_unmet'
        emit();print(json.dumps(summary),flush=True);return
    validation=dict(admitted)
    if r1_manifest:
        for stream,entry in r1_manifest['pools'].items():
            file=Path(entry['path'])
            if sha(file)!=entry['sha256']:raise ValueError('R1 replay pool changed')
            validation[stream]=[json.loads(line) for line in file.read_text().splitlines() if line]
    validate_pools(validation,benchmark='bfcl',round_id=a.round_id,amendment=amendment,
        r1_through_pass=r1_manifest.get('r1_through_pass') if r1_manifest else None)
    directory=scope/'frozen-pools';directory.mkdir(parents=True,exist_ok=True);fingerprints={}
    for name,rows in admitted.items():
        data=b''.join((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode() for row in rows)
        file=directory/(name+'.jsonl')
        if file.exists():
            if file.read_bytes()!=data:raise ValueError('Refusing to change frozen pool')
        else:
            with file.open('xb') as stream:stream.write(data)
        file.chmod(0o400);fingerprints[name]={'path':str(file),'sha256':sha(file),'rows':len(rows)}
    if r1_manifest:fingerprints.update(r1_manifest['pools'])
    proof={'benchmark':'bfcl','round':a.round_id,'pools':fingerprints,'base_selection_sha256':gate_sha,
        'through_pass':a.through_pass,'all_requested_passes_complete':True,'seed':17,'strict_flipped_tasks':len(successful)}
    if parent:proof.update(parent_artifact_sha256=parent['checkpoint_sha256'],r1_pool_manifest_sha256=parent['pool_manifest_sha256'])
    if amendment:
        for key in ('admission_amendment','admission_amendment_sha256','split_sha256','protocol_sha256',
                    'base_selection','r1_through_pass','r1_epochs'):
            proof[key]=r1_manifest[key]
        proof['r2_epochs']=2
    proof_sha=freeze_manifest(directory/'pool-manifest.json',proof)
    capability=json.loads(os.environ['MODERN_POOL_ARCHIVE'])
    receipt=archive_chunk(scope,list(directory.glob('*.jsonl'))+[directory/'pool-manifest.json']+([coverage_file] if coverage else []),
                          directory/'frozen-pools.tar.gz',capability)
    summary.update(status='frozen',pools=fingerprints,pool_manifest_sha256=proof_sha,archive=receipt,
        frozen_dorm_classes=dict(Counter(r['action_class'] for r in admitted[f'dorm_r{a.round_id}'])))
    emit();print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
