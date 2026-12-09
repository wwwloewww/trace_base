"""Freeze all 360 official query identities without exposing sealed payloads."""
import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path


def main():
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    source=next((base/'sources/deepplanning').glob('qwen-agent-*.tar.gz'))
    root=base/'data/deepplanning';root.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,'/workspace/trace-base-closure-cuda/cross/modern')
    from benchmark_data import canonical,freeze_manifest,stratified_split
    rows={k:{} for k in ('Travel-EN','Travel-ZH','Shopping-EN')};sources=[]
    with tarfile.open(source) as archive:
        for member in archive:
            if not member.isfile() or '/benchmark/deepplanning/' not in member.name:continue
            relative=member.name.split('/benchmark/deepplanning/',1)[1]
            category=None;level=None
            if relative=='travelplanning/data/travelplanning_query_en.json':category='Travel-EN'
            elif relative=='travelplanning/data/travelplanning_query_zh.json':category='Travel-ZH'
            elif relative.startswith('shoppingplanning/data/level_') and relative.endswith('_query_meta.json'):
                category='Shopping-EN';level=int(Path(relative).name.split('_')[1])
            if category:
                data=archive.extractfile(member).read();items=json.loads(data)
                sources.append({'path':relative,'sha256':hashlib.sha256(data).hexdigest(),'count':len(items)})
                for item in items:
                    identifier=category+':'+(f'level{level}:' if level else '')+str(item['id'])
                    if identifier in rows[category]:raise ValueError('Duplicate query identity')
                    rows[category][identifier]={'id':identifier,'category':category,'level':level,'task':item}
            # Vendor only official implementation, schemas and requirements;
            # query files stay exclusively in their explicit data-role store.
            elif (relative.endswith(('.py','requirements.txt')) or '/tools/' in relative and relative.endswith('.json')):
                path=Path(relative)
                if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe source member')
                dest=base/'vendor/deepplanning'/path;dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(archive.extractfile(member).read())
    manifest=stratified_split({k:list(v) for k,v in rows.items()},
                              {'train_r1':50,'train_r2':20,'dev':20,'test':30})
    manifest.update(benchmark='DeepPlanning',official_code_commit=source.name.removeprefix('qwen-agent-').removesuffix('.tar.gz'),
                    hf_dataset_revision='213876cce679f993a476d01042e13d111c0e3648',sources=sources)
    split_sha=freeze_manifest(root/'deepplanning_split.json',manifest)
    for role,items in manifest['roles'].items():
        data=b''.join((json.dumps(rows[x['category']][x['id']],ensure_ascii=False)+'\n').encode() for x in items)
        dest=root/(role+'.jsonl')
        if dest.exists():
            if dest.read_bytes()!=data:raise ValueError('Refusing to replace frozen query partition')
        else:
            with dest.open('xb') as stream:stream.write(data)
        dest.chmod(0o400)
    bundle=base/'sources/deepplanning/deepplanning-frozen-partitions.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:archive.add(root,arcname='deepplanning')
    upload=json.loads(os.environ['MODERN_PARTITIONS_ARCHIVE']);sha=hashlib.sha256(bundle.read_bytes()).hexdigest()
    with bundle.open('rb') as stream:
        req=urllib.request.Request(upload['put'],data=stream,method='PUT',headers={
            'Content-Type':'application/octet-stream','Content-Length':str(bundle.stat().st_size)})
        with urllib.request.urlopen(req,timeout=120) as response:assert response.status==200
    h=hashlib.sha256()
    with urllib.request.urlopen(upload['get'],timeout=120) as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    assert h.hexdigest()==sha
    output=Path(os.environ['TRACE_JOB_OUTPUT'])
    (output/'deepplanning_split.json').write_bytes(canonical(manifest))
    (output/'freeze-summary.json').write_bytes(canonical({'passed':True,'split_sha256':split_sha,
        'counts':{k:len(v) for k,v in manifest['roles'].items()},'source_files':sources,
        'partition_archive_sha256':sha,'partition_archive_bytes':bundle.stat().st_size,
        'partition_archive_object':upload['object'],'full_oss_readback_verified':True,
        'test_payload_returned':False,'test_used_for_research':False,'remote_data_root':str(root),
        'databases_not_yet_extracted':True}))
    print(json.dumps({'passed':True,'counts':{k:len(v) for k,v in manifest['roles'].items()},'split_sha256':split_sha}),flush=True)


if __name__=='__main__':main()
