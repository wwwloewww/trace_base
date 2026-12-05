import hashlib,json,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from safetensors import safe_open
import torch

root=Path(__file__).parent;w=root/'calibration/w00';out=w/'retrieved/output/smoke'
from validate_calibration import require_passing

meta, _ = require_passing()
families=['Clean','Heat','Cool','PickTwo']
previous=root.parent/'kv-gate1b-final'

def checked_source(path, expected):
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    return safe_open(path, framework='pt')

init=previous/'init-export/w00/retrieved/output/smoke/kv-prefix-step-000000.safetensors'
with (safe_open(out/'fusion-full.safetensors', framework='pt') as full,
      safe_open(out/'fusion-hot.safetensors', framework='pt') as hot,
      checked_source(init, meta['inputs']['initial_sha256']) as base):
    assert 'pu.pooling' in full.keys()
    assert set(hot.keys()) == {key for key in full.keys() if not key.startswith('module.Heat.')}
    assert all(torch.equal(full.get_tensor(key), hot.get_tensor(key)) for key in hot.keys())
    for key in ('keys','values'):
        assert base.get_tensor(key).dtype==torch.bfloat16 and torch.equal(full.get_tensor(f'base.{key}'), base.get_tensor(key))
    for family in families:
        path=previous/f'train-{family.lower()}/w00/retrieved/output/smoke/kv-prefix-step-000016.safetensors'
        with checked_source(path, meta['inputs']['cohorts'][family]['checkpoint_sha256']) as source:
            for key in ('keys','values'):
                delta=full.get_tensor(f'module.{family}.{key}')
                assert delta.dtype==torch.float32 and torch.equal(delta, source.get_tensor(key).float()-base.get_tensor(key).float())
                assert torch.count_nonzero(delta[:, :, 0, :])>0
                exact=full.get_tensor(f'module.{family}.exact_{key}')
                assert torch.equal(exact.view(torch.uint8),source.get_tensor(key).view(torch.uint8))

def put(stage):
    path=out/f'fusion-{stage}.safetensors'
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert sha==meta['artifact_sha256'][stage]
    mounted=families if stage=='full' else [f for f in families if f!='Heat']
    with safe_open(path,framework='np') as f:
        assert {k.split('.')[1] for k in f.keys() if k.startswith('module.')}==set(mounted)
        for name in ['base',*(f'module.{family}' for family in mounted)]:
            assert all(f.get_slice(f'{name}.{key}').get_shape()==[36,8,32,128] for key in ('keys','values'))
    key=f'visual-intelligence/example-namespace/trace-base/alfworld/kv-gate2c-v3/{stage}/{sha}/fusion.safetensors'
    subprocess.run(['/usr/local/bin/ossutil','cp','-f',str(path),'oss://trace-example-bucket/'+key],check=True,capture_output=True)
    folder=root/f'eval-{stage}';folder.mkdir(exist_ok=True)
    (folder/'fusion-asset.json').write_text(json.dumps({'object_key':key,'size':path.stat().st_size,'sha256':sha,
                'families':families,'mounted':mounted,'config_lock':meta['locked']},indent=2)+'\n')
    print(stage,sha,mounted,flush=True)

with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(put,('full','hot')))
