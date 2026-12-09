"""Prepare an idle retained worker from the verified dependency archive, no task payloads."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import tarfile
from pathlib import Path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--code-root',type=Path,required=True);a=parser.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    archive=base/'sources/software/deepplanning-dependencies.tar.gz'
    expected='449a3ca38025b5b3b2ec1dc57bf17381847f6efc3f5dfb7d730e35fdd6e0897d'
    digest=hashlib.sha256()
    with archive.open('rb') as stream:
        while block:=stream.read(8*1024*1024):digest.update(block)
    if digest.hexdigest()!=expected:raise ValueError('Archived dependency snapshot changed')
    versions={name:importlib.metadata.version(name) for name in ('torch','transformers')}
    work=Path('/dev/shm/trace-modern-benchmarks-20261210')/Path(os.environ.get('HOSTNAME','worker')).name
    work.mkdir(parents=True,exist_ok=True)
    stat=os.statvfs(work)
    if stat.f_bavail*stat.f_frsize<512*1024**2:raise OSError('Insufficient project software work-disk space')
    with tarfile.open(archive) as bundle:
        for member in bundle:
            relative=Path(member.name)
            if not relative.parts or relative.parts[0]!='deepplanning-deps':continue
            if relative.is_absolute() or '..' in relative.parts or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe dependency archive member')
            destination=work/relative
            if member.isdir():destination.mkdir(parents=True,exist_ok=True);continue
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(bundle.extractfile(member).read())
    sys.path[:0]=[str(work/'deepplanning-deps'),str(a.code_root/'src')]
    from dormant_kv.deepplanning_env import load_tools
    modules=('pandas','numpy','rank_bm25','json5','jsonschema','pydantic')
    available={name:importlib.util.find_spec(name) is not None for name in modules}
    if not all(available.values()):raise RuntimeError('Missing restored planning dependency')
    import pandas,json5,jsonschema,rank_bm25
    en=load_tools(base/'vendor/deepplanning','travelplanning',language='en')
    zh=load_tools(base/'vendor/deepplanning','travelplanning',language='zh')
    shopping=load_tools(base/'vendor/deepplanning','shoppingplanning')
    if (len(en),len(zh),len(shopping))!=(9,9,15) or en is zh:raise ValueError('Planning tool registration mismatch')
    after={name:importlib.metadata.version(name) for name in versions}
    if after!=versions:raise ValueError('Base CUDA framework unexpectedly changed')
    report={'passed':True,'dependency_archive_sha256':expected,'dependency_available':available,
        'travel_en_tools':len(en),'travel_zh_tools':len(zh),'shopping_tools':len(shopping),
        'travel_language_registries_separate':True,'framework_versions':versions,
        'torch_transformers_unchanged':True,'software_target':str(work/'deepplanning-deps'),
        'task_payloads_read':0,'database_payloads_read':0,'models_loaded':0,'paid_API_requests':0}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'deepplanning-ready.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
