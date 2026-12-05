"""Release each verified Step 46 checkpoint onto the full paired development set."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from dormant_kv.alfworld_env import list_games
from validate_training import ROOT, digest, read


def prepare():
    training=read(ROOT/'training-summary.json')
    active=[branch for branch in ('kv','lora') if training[branch]['eligible']]
    if not active:
        raise SystemExit('No eligible training checkpoint')
    data=Path('work/alfworld-assets/json_2.1.1')
    families=['Clean','Heat','Cool','PickTwo']
    bare=ROOT.parent/'bare-gate1-v1'
    ref=read(bare/'w00/plan.json')
    expected=Counter(read(path)['task_id'] for path in bare.glob('w*/retrieved/output/smoke/no-think/*/*.json'))
    actual=[g for g in list_games(data,'valid_seen') if g.family in families]
    assert len(actual)==92 and Counter(g.task_id for g in actual)==expected
    tw=next(Path('work/alfworld-uv-cache/sdists-v11/index').glob('*/textworld/1.8.0/*/src'))
    dependencies=ROOT.parent/'dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json'
    dp=read(dependencies)['sha256']
    assets={}
    for branch in active:
        info=training[branch]['checkpoints']['46']
        path=Path(info['path'])
        assert digest(path)==info['sha256'] and path.stat().st_size==info['size']
        object_key=f'visual-intelligence/example-namespace/trace-base/alfworld/stage3b/{branch}/{info["sha256"]}/step46.safetensors'
        subprocess.run(['/usr/local/bin/ossutil','cp','-f',str(path),'oss://trace-example-bucket/'+object_key],
                       capture_output=True,check=True)
        folder=ROOT/f'eval-{branch}'
        folder.mkdir(exist_ok=True)
        asset=folder/f'{branch}-asset.json'
        asset.write_text(json.dumps({'object_key':object_key,'sha256':info['sha256'],'size':info['size'],
                      'families':families,'step':46,'input_sha256':training[branch]['config']['input_sha256']},indent=2)+'\n')
        assets[branch]=(asset,info['sha256'])

    def pack(job):
        branch,shard=job;name=f'w{shard:02d}'
        folder=ROOT/f'eval-{branch}'/name
        asset,sha=assets[branch]
        if not (folder/'plan.json').is_file():
            subprocess.run([sys.executable,'scripts/nebula/prepare_alfworld_baseline.py','--data-dir',str(data),
                        '--textworld-source',str(tw),'--run-dir',str(folder),
                        '--run-id',f'trace-alfworld-stage3b-{branch}-step46-{name}',
                        '--seed','101','--modes','no-think','--families',*families,'--environment-feedback',
                        '--per-family','0','--shards','46','--shard',str(shard),f'--{branch}-asset',str(asset),
                        '--dependencies-asset',str(dependencies)],check=True,stdout=subprocess.DEVNULL)
        plan=read(folder/'plan.json')
        assert plan[f'{branch}_sha256']==sha and plan['dependencies_sha256']==dp
        assert all(plan[k]==ref[k] for k in ('model_revision','data_zip_sha256','seed','modes','split','environment_feedback'))

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(pack,[(branch,i) for i in range(46) for branch in active]))
    print('Prepared eval groups',active,flush=True)


if __name__=='__main__':
    prepare()
