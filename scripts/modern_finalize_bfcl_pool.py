"""Audit complete train-only seed passes; freeze admitted R1 pools or gate the next pass."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--prerequisites',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True);p.add_argument('--through-pass',type=int,choices=[0,1,2],required=True)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write,archive_chunk
    from dormant_kv.benchmark_data import freeze_manifest
    from dormant_kv.benchmark_pools import balanced_dorm
    from dormant_kv.benchmark_training import validate_pools
    gate=json.loads(a.prerequisites.read_text());gate_sha=sha(a.prerequisites)
    manifest_file=base/'data/bfcl_v4_mt/bfcl_v4_mt_split.json'
    if sha(manifest_file)!=gate['split_sha256']:raise ValueError('Frozen split changed')
    manifest=json.loads(manifest_file.read_text());ids={r['id'] for r in manifest['roles']['train_r1']}
    if len(ids)!=400:raise ValueError('Unexpected frozen R1 cohort')
    scope=base/'results/bfcl_r1'/gate['model_revision']/gate_sha[:16]
    pending=set(ids);all_records=[];successful={};missing=[]
    for number in range(a.through_pass+1):
        statuses=scope/'status'/f'pass{number}'
        expected=set(pending)
        for identifier in sorted(expected):
            file=statuses/(identifier+'.json')
            if not file.exists():missing.append({'pass':number,'task_id':identifier});continue
            record=json.loads(file.read_text())
            if (record['task_id']!=identifier or record['source_split']!='train_r1'
                    or record['model_revision']!=gate['model_revision'] or record['reflection_pass']!=number):
                raise ValueError('Collection identity/protocol mismatch')
            all_records.append(record)
            if record['root_success'] or record['strict_flip']:pending.discard(identifier)
            if record['strict_flip']:
                candidates=list((scope/f'pass{number}').glob(f'shard*-of-*/{identifier}/pool-candidates.json'))
                if len(candidates)!=1:raise ValueError('Ambiguous successful branch candidates')
                successful[identifier]=json.loads(candidates[0].read_text())
        if missing:break
    output=Path(os.environ['TRACE_JOB_OUTPUT'])
    summary={'all_requested_passes_complete':not missing,'through_pass':a.through_pass,
        'original_R1_tasks':len(ids),'task_seed_cases_completed':len(all_records),'missing_cases':len(missing),
        'strict_flipped_tasks':len(successful),'remaining_failed_tasks':len(pending),
        'base_selection_sha256':gate_sha,'split_sha256':gate['split_sha256'],
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0}
    if missing:
        summary['status']='collection_running';write(output/'pool-audit.json',summary);return
    wake=[];dorm=[]
    for result in successful.values():wake.extend(result['wake']);dorm.extend(result['dorm'])
    def unique(rows):
        values={}
        for r in rows:
            if r['task_id'] not in ids or r['source_split']!='train_r1':raise ValueError('Non-R1 training candidate')
            values.setdefault((r['task_id'],r['prompt_sha256']),r)
        return sorted(values.values(),key=lambda r:hashlib.sha256(f"17:{r['task_id']}:{r['prompt_sha256']}".encode()).hexdigest())
    wake=unique(wake);dorm=unique(dorm)
    summary.update(unique_wake_candidates=len(wake),unique_dorm_candidates=len(dorm),
                   dorm_candidate_classes=dict(Counter(r['action_class'] for r in dorm)))
    admitted=None
    for count in range(min(240,len(wake)),159,-1):
        try:selected_dorm=balanced_dorm(wake[:count],dorm)
        except ValueError:continue
        admitted={'wake_r1':wake[:count],'dorm_r1':selected_dorm};break
    if admitted is None:
        summary['training_pool_target_unmet']=True
        if a.through_pass<2:
            proof={'previous_full_scan_complete':True,'training_pool_target_unmet':True,
                'approved_reflection_pass':a.through_pass+1,'base_selection_sha256':gate_sha,
                'source':'preauthorized goal: up to two extra seeds after a complete initial scan',
                'remaining_failed_tasks':len(pending),'strict_flipped_tasks':len(successful)}
            destination=scope/f'pass{a.through_pass+1}-proof.json';write(destination,proof)
            summary.update(status='additional_seed_pass_required',next_pass_proof=str(destination))
        else:summary['status']='three_passes_exhausted_target_unmet'
        write(output/'pool-audit.json',summary);print(json.dumps(summary),flush=True);return
    validate_pools(admitted,benchmark='bfcl',round_id=1)
    directory=scope/'frozen-pools';directory.mkdir(parents=True,exist_ok=True);fingerprints={}
    for name,rows in admitted.items():
        data=b''.join((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode() for row in rows)
        file=directory/(name+'.jsonl')
        if file.exists():
            if file.read_bytes()!=data:raise ValueError('Refusing to change frozen pool')
        else:
            with file.open('xb') as stream:stream.write(data)
        file.chmod(0o400);fingerprints[name]={'path':str(file),'sha256':sha(file),'rows':len(rows)}
    proof={'benchmark':'bfcl','round':1,'pools':fingerprints,'base_selection_sha256':gate_sha,
        'through_pass':a.through_pass,'all_requested_passes_complete':True,'seed':17,'strict_flipped_tasks':len(successful)}
    proof_sha=freeze_manifest(directory/'pool-manifest.json',proof)
    capability=json.loads(os.environ['MODERN_POOL_ARCHIVE'])
    receipt=archive_chunk(directory,list(directory.glob('*.jsonl'))+[directory/'pool-manifest.json'],
                          directory/'frozen-pools.tar.gz',capability)
    summary.update(status='frozen',pools=fingerprints,pool_manifest_sha256=proof_sha,archive=receipt,
        frozen_dorm_classes=dict(Counter(r['action_class'] for r in admitted['dorm_r1'])))
    write(output/'pool-audit.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
