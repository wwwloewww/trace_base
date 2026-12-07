"""Logical completion across preserved partial infrastructure attempts."""
import json
from pathlib import Path
def read(path):return json.loads(path.read_text())

def task_files(folder):
    return [file for file in sorted((folder/'retrieved/output').glob('*.json')) if 'task_id' in read(file)]

def children(folder):
    m=read(folder/'partial-recovery.json');result=[]
    for name in m.get('recovery_folders',[]):
        assert Path(name).name==name;result.append(folder.parent/name)
    for identity in m.get('recovery_jobs',[]):
        assert identity.startswith('cross-') and all(c.isalnum() or c=='-' for c in identity)
        matches=list(folder.parent.glob('slot??-'+identity+'/plan.json'));assert len(matches)<=1
        result.append(matches[0].parent if matches else None)
    return result

def logical_files(folder,seen=None):
    seen=set() if seen is None else seen;assert folder not in seen,'Recovery cycle';seen=seen|{folder}
    manifest=folder/'partial-recovery.json';files=task_files(folder)
    if manifest.exists():
        for child in children(folder):
            if child is not None:files.extend(logical_files(child,seen))
    return files

def logical_done(folder,seen=None):
    seen=set() if seen is None else seen;assert folder not in seen,'Recovery cycle';seen=seen|{folder}
    receipt=folder/'retrieval.json'
    if not receipt.exists():return False
    result=read(receipt);assert result['full_oss_readback_verified']
    if result['exit_code']==0:return True
    manifest=folder/'partial-recovery.json'
    if not manifest.exists():
        if (folder/'retrieved/output/yielded-for-repartition.json').exists():return False
        raise RuntimeError('Infrastructure failure needs missing-ID-only recovery: '+folder.name)
    recovery=read(manifest);assert recovery['failure_class'] in ('temporary_disk_quota','planned_repartition') and recovery['original_archive_sha256']==result['archive_sha256']
    for child in children(folder):
        if child is None or not logical_done(child,seen):return False
    ids=[read(file)['task_id'] for file in logical_files(folder)]
    expected=read(folder/'plan.json')['spec']['items'];assert len(ids)==len(set(ids)) and set(ids)==set(expected)
    return True
