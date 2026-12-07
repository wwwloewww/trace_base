"""Logical completion across preserved partial infrastructure attempts."""
import json
from pathlib import Path
def read(path):return json.loads(path.read_text())

def task_files(folder):
    return [file for file in sorted((folder/'retrieved/output').glob('*.json')) if 'task_id' in read(file)]

def logical_files(folder):
    manifest=folder/'partial-recovery.json';files=task_files(folder)
    if manifest.exists():
        for name in read(manifest)['recovery_folders']:files.extend(task_files(folder.parent/name))
    return files

def logical_done(folder):
    receipt=folder/'retrieval.json'
    if not receipt.exists():return False
    result=read(receipt);assert result['full_oss_readback_verified']
    if result['exit_code']==0:return True
    manifest=folder/'partial-recovery.json'
    if not manifest.exists():raise RuntimeError('Infrastructure failure needs missing-ID-only recovery: '+folder.name)
    recovery=read(manifest);assert recovery['failure_class']=='temporary_disk_quota' and recovery['original_archive_sha256']==result['archive_sha256']
    for name in recovery['recovery_folders']:
        child=folder.parent/name;receipt=child/'retrieval.json'
        if not receipt.exists():return False
        value=read(receipt);assert value['exit_code']==0 and value['full_oss_readback_verified']
    ids=[read(file)['task_id'] for file in logical_files(folder)]
    expected=read(folder/'plan.json')['spec']['items'];assert len(ids)==len(set(ids)) and set(ids)==set(expected)
    return True
