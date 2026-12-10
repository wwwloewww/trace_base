"""Apply the explicitly approved scene split from original source, not old sealed files."""
import argparse
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

APPROVED='816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0'
SOURCE='f1f66be2e6df783146d9ab87660b4655c3ce400f25d7de1eff215e681d3d0fec'


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_data import canonical,freeze_manifest
    from modern_collect_bfcl import sha,write,archive_chunk
    proposal=json.loads(os.environ['MODERN_APPROVED_SCENE_PROPOSAL'])['proposed_manifest']
    if hashlib.sha256(canonical(proposal)).hexdigest()!=APPROVED:raise PermissionError('Proposal differs from the explicitly approved fingerprint')
    if {k:len(v) for k,v in proposal['roles'].items()}!={'train_r1':150,'train_r2':60,'dev':60,'test':90}:raise ValueError('Approved role counts changed')
    role_by_id={r['id']:role for role,rows in proposal['roles'].items() for r in rows}
    if len(role_by_id)!=360:raise ValueError('Duplicate scene identity')
    for identifier,role in role_by_id.items():
        if identifier.startswith('Travel-EN:') and role_by_id['Travel-ZH:'+identifier.split(':',1)[1]]!=role:raise ValueError('Shared scene crossed roles')
    source=base/'sources/deepplanning/qwen-agent-31a4d36d123688581a9e9744427272b33ce940e0.tar.gz'
    if sha(source)!=SOURCE:raise ValueError('Pinned source archive changed')
    rows={}
    with tarfile.open(source) as tar:
        for member in tar:
            if not member.isfile() or '/benchmark/deepplanning/' not in member.name:continue
            relative=member.name.split('/benchmark/deepplanning/',1)[1];category=None;level=None
            if relative=='travelplanning/data/travelplanning_query_en.json':category='Travel-EN'
            elif relative=='travelplanning/data/travelplanning_query_zh.json':category='Travel-ZH'
            elif relative.startswith('shoppingplanning/data/level_') and relative.endswith('_query_meta.json'):
                category='Shopping-EN';level=int(Path(relative).name.split('_')[1])
            if category is None:continue
            # Opaque repartitioning only. No old test file is opened and no
            # query, constraint or answer is sent to a model or control output.
            for item in json.loads(tar.extractfile(member).read()):
                identifier=category+':'+(f'level{level}:' if level else '')+str(item['id'])
                if identifier in rows:raise ValueError('Duplicate original query')
                rows[identifier]={'id':identifier,'category':category,'level':level,'task':item}
    if set(rows)!=set(role_by_id):raise ValueError('Approved identities differ from original source')
    directory=base/'data/deepplanning-scene-v1';directory.mkdir(parents=True,exist_ok=True)
    fingerprint=freeze_manifest(directory/'deepplanning_split.json',proposal);parts={}
    for role,items in proposal['roles'].items():
        payload=b''.join((json.dumps(rows[r['id']],ensure_ascii=False)+'\n').encode() for r in items)
        file=directory/(role+'.jsonl')
        if file.exists():
            if file.read_bytes()!=payload:raise ValueError('Versioned partition changed')
        else:
            with file.open('xb') as stream:stream.write(payload)
        file.chmod(0o400);parts[role]={'rows':len(items),'sha256':hashlib.sha256(payload).hexdigest()}
    decision={'approved_for_research':True,'source':'explicit user split decision','split_sha256':fingerprint,
        'shared_scene_cross_role_count':0,'original_split_preserved':True,'authorization':'user goal revision 2026-12-10: approve proposed scene isolation'}
    freeze_manifest(directory/'split-decision.json',decision)
    archive=archive_chunk(base/'data',[directory],directory/'opaque-partitions.tar.gz',json.loads(os.environ['MODERN_SCENE_PARTITIONS_ARCHIVE']))
    report={'passed':True,'active_data_root':str(directory),'split_sha256':fingerprint,'partitions':parts,
        'shared_scene_cross_role_count':0,'old_sealed_test_files_opened':0,'test_cases_evaluated':0,
        'original_source_opaque_partitioning':True,'original_split_preserved':True,'archive':archive,'decision':decision,'paid_API_requests':0}
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'scene-refreeze-complete.json',report)
    print(json.dumps({k:report[k] for k in ['passed','split_sha256','shared_scene_cross_role_count','old_sealed_test_files_opened']}),flush=True)


if __name__=='__main__':main()
