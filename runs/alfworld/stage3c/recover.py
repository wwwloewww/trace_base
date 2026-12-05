"""Rebind an exact shard only after its prior platform attempt is confirmed failed."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path('scripts/nebula').resolve()))
from prepare_alfworld_baseline import bind_transfer, write_json

root=Path(__file__).parent
stage=root/sys.argv[1]
repo=Path.cwd()
dependencies=json.loads((root.parent/'dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json').read_text())
for name in sys.argv[2:]:
    folder=stage/name
    task=json.loads((folder/'task-status.json').read_text())['task']
    receipt=json.loads((folder/'receipt.json').read_text())
    assert task['task_id']==receipt['task_id'] and task['status'] in {'failed','terminated','killed','cancelled'},task['status']
    plan=json.loads((folder/'plan.json').read_text());bundle=Path(plan['bundle'])
    sha=plan.get('data_zip_sha256')
    if sha:
        assert hashlib.sha256((bundle/'alfworld-games.zip').read_bytes()).hexdigest()==sha
    attempt_base=folder/'attempts'
    attempt_base.mkdir(exist_ok=True)
    attempt=attempt_base/receipt['task_id'];attempt.mkdir(exist_ok=False)
    shutil.copy2(folder/'plan.json',attempt/'plan.json')
    for filename in ('task-status.json','status.json','receipt.json','submission.log','result.tar.gz','retrieved'):
        path=folder/filename
        if path.exists(): path.rename(attempt/filename)
    original=plan['run_id'].split('-retry')[0]
    plan['run_id']=f'{original}-retry{len(list(attempt_base.iterdir()))}'
    assets={}
    if plan.get('dependencies_sha256'):
        assert plan['dependencies_sha256']==dependencies['sha256']
        assets['alfworld-python.tar.gz']=dependencies
    if plan.get('kv_sha256'):
        kv=json.loads((stage/'kv-asset.json').read_text())
        assert kv['sha256']==plan['kv_sha256']
        assets['kv-prefix.safetensors']=kv
    if plan.get('lora_sha256'):
        lora=json.loads((stage/'lora-asset.json').read_text())
        assert lora['sha256']==plan['lora_sha256']
        assets['lora.safetensors']=lora
    if plan.get('base_kv_sha256'):
        parent=json.loads((root/'collect-m1/kv-asset.json').read_text())
        assert parent['sha256']==plan['base_kv_sha256']
        assets['parent-kv.safetensors']=parent
    if plan.get('fusion_sha256'):
        fusion=json.loads((stage/'fusion-asset.json').read_text())
        assert fusion['sha256']==plan['fusion_sha256']
        assets['fusion.safetensors']=fusion
    if plan.get('stage') == 'fusion-calibrate':
        previous=root.parent/'kv-gate1b-final'
        initial=json.loads((previous/'eval-init/kv-asset.json').read_text())
        assert initial['sha256']==plan['initial_sha256']
        assets['initial.safetensors']=initial
        for family, source in plan['cohorts'].items():
            loaded=json.loads((previous/f'eval-{family.lower()}/kv-asset.json').read_text())
            assert loaded['sha256']==source['checkpoint_sha256']
            assets[f'{family.lower()}.safetensors']=loaded
    bind_transfer(repo,bundle,plan,assets)
    write_json(folder/'plan.json',plan)
    print(name,receipt['task_id'],plan['run_id'])
