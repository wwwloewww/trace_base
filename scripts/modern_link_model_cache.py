"""Expose existing OSS/Jindo 8B objects at the frozen cache alias; no downloads."""
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    revision='b968826d9c46dd6066d109eabc6255188de91218'
    root=Path('/workspace/trace-base-closure-cuda/cross/modern')
    manifest=json.loads((root/'student_assets_oss.json').read_text())
    assert manifest['revision']==revision
    relative='PROJECT_USER/trace-base/models/Qwen3-8B/'+revision
    candidates=[Path('/jindofs_temp')/relative,Path('/jindofs_temp/visual-intelligence')/relative,
                Path('/jindofs_temp/PROJECT_BUCKET/visual-intelligence')/relative,
                Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/models/Qwen3-8B')]
    checked=[];selected=None
    for path in candidates:
        config=path/'config.json';exists=config.is_file();checked.append({'path':str(path),'config_exists':exists})
        if not exists:continue
        if hashlib.sha256(config.read_bytes()).hexdigest()!=manifest['files']['config.json']['sha256']:continue
        if not all((path/name).is_file() and (path/name).stat().st_size==entry['size'] for name,entry in manifest['files'].items()):continue
        selected=path;break
    restored=[]
    if selected is None and os.environ.get('MODERN_EXISTING_OSS_MODEL'):
        # A new retained pod may not have the older pods' cache. Restore only
        # the already archived revision into the project Jindo disk, never HF
        # or the container root disk. Capabilities stay out of all reports.
        capabilities=json.loads(os.environ['MODERN_EXISTING_OSS_MODEL'])
        if set(capabilities)!=set(manifest['files']):raise ValueError('Incomplete archived-model capabilities')
        selected=candidates[-1];selected.mkdir(parents=True,exist_ok=True)
        def restore(item):
            name,entry=item
            if Path(name).name!=name:raise ValueError('Unsafe asset name')
            dest=selected/name
            def digest(path):
                h=hashlib.sha256()
                with path.open('rb') as source:
                    while block:=source.read(8*1024*1024):h.update(block)
                return h.hexdigest()
            if dest.is_file() and dest.stat().st_size==entry['size'] and digest(dest)==entry['sha256']:
                return {'name':name,'bytes_restored':0,'sha256':entry['sha256']}
            partial=dest.with_name(dest.name+'.oss-restoring');h=hashlib.sha256();size=0
            with urllib.request.urlopen(capabilities[name],timeout=180) as source,partial.open('wb') as target:
                while block:=source.read(8*1024*1024):target.write(block);h.update(block);size+=len(block)
            if size!=entry['size'] or h.hexdigest()!=entry['sha256']:
                partial.unlink(missing_ok=True);raise ValueError('Archived model integrity mismatch')
            partial.replace(dest)
            print(json.dumps({'existing_OSS_asset_restored':name,'bytes':size}),flush=True)
            return {'name':name,'bytes_restored':size,'sha256':entry['sha256']}
        with ThreadPoolExecutor(max_workers=2) as executor:restored=list(executor.map(restore,manifest['files'].items()))
    result={'candidates':checked,'passed':selected is not None,'HF_downloads':0,
            'weight_bytes_copied':sum(r['bytes_restored'] for r in restored),
            'existing_OSS_assets_restored':restored,'new_weight_destination':'project_Jindo_only'}
    if selected:
        alias=Path('/workspace/trace-base-closure-cuda/models/Qwen3-8B');alias.parent.mkdir(parents=True,exist_ok=True)
        if alias.is_symlink() and not alias.exists():alias.unlink()
        if not alias.exists():alias.symlink_to(selected,target_is_directory=True)
        else:assert alias.resolve()==selected.resolve()
        result.update(alias=str(alias),existing_Jindo_model=str(selected),revision=revision,
            config_sha256=manifest['files']['config.json']['sha256'],all_object_sizes_match=True)
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'model-cache-link.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if not selected:raise RuntimeError('Existing Jindo model path not located; no download attempted')


if __name__=='__main__':main()
