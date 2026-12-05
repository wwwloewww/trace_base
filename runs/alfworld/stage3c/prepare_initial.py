"""Prepare the exposure control and fresh train-only M1 rollback collection."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).parent
PARENT=ROOT.parent
DATA=Path('work/alfworld-assets/json_2.1.1')
FAMILIES=['Clean','Heat','Cool','PickTwo']
PROVENANCE=('rollback-gate1-v1','picktwo-gate1b-v1','kv-gate1b-final/collect-wave1','kv-gate1b-final/collect-wave2')
STEP16='04228849478cd37fd40441ab728eb674ecc7c88b0bd3826a082c0e586c1adf72'


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def assets():
    folder=ROOT/'eval-step16'
    folder.mkdir(exist_ok=True)
    previous=read(PARENT/'stage3a/training-summary.json')['kv']['checkpoints']['16']
    path=Path(previous['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==previous['sha256']==STEP16
    key=f'visual-intelligence/example-namespace/trace-base/alfworld/stage3c/{STEP16}/step16.safetensors'
    subprocess.run(['/usr/local/bin/ossutil','cp','-f',str(path),'oss://trace-example-bucket/'+key],
                   check=True,capture_output=True)
    resource=folder/'kv-asset.json'
    write(resource,{'object_key':key,'sha256':STEP16,'size':path.stat().st_size,'families':FAMILIES,'step':16})
    m1=PARENT/'stage3b/eval-kv/kv-asset.json'
    checkpoint=read(PARENT/'stage3b/training-summary.json')['kv']['checkpoints']['46']
    assert read(m1)['sha256']==checkpoint['sha256']==hashlib.sha256(Path(checkpoint['path']).read_bytes()).hexdigest()
    collect=ROOT/'collect-m1'
    collect.mkdir(exist_ok=True)
    write(collect/'kv-asset.json',read(m1))
    return resource,collect/'kv-asset.json'


def main():
    control,m1=assets()
    previous=read(PARENT/'bare-gate1-v1/w00/plan.json')
    tw=next(Path('work/alfworld-uv-cache/sdists-v11/index').glob('*/textworld/1.8.0/*/src'))
    shared=PARENT/'dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json'
    excluded=set()
    for source in PROVENANCE:
        for file in sorted((PARENT/source).glob('w*/plan.json')):
            spec=read(file)
            assert spec['split']=='train' and spec['stage']=='collect'
            excluded.update(spec['game_ids'])
    for file in (PARENT/'stage3a/mixed-182.jsonl',PARENT/'stage3b/anchor-182.jsonl'):
        excluded.update(json.loads(line)['task_id'] for line in file.read_text().splitlines())
    exclusions=ROOT/'excluded-train-games.json'
    write(exclusions,sorted(excluded))

    def prepare(job):
        phase,i=job
        collecting=phase=='collect-m1'
        asset=m1 if collecting else control
        folder=ROOT/phase/f'w{i:02d}'
        command=[sys.executable,'scripts/nebula/prepare_alfworld_baseline.py','--data-dir',str(DATA),
                 '--textworld-source',str(tw),'--run-dir',str(folder),'--run-id',f'trace-alfworld-stage3c-{phase}-w{i:02d}',
                 '--modes','no-think','--families',*FAMILIES,'--environment-feedback','--shard',str(i),
                 '--kv-asset',str(asset),'--dependencies-asset',str(shared)]
        if collecting:
            command.extend(['--seed','17','--per-family','40','--shards','80','--collect',
                            '--max-branches','16','--sample-branches','--exclude-train-games',str(exclusions)])
        else:
            command.extend(['--seed','101','--per-family','0','--shards','46'])
        if not (folder/'plan.json').exists():
            subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        plan=read(folder/'plan.json')
        assert plan['kv_sha256']==read(asset)['sha256'] and plan['dependencies_sha256']==read(shared)['sha256']
        assert plan['model_revision']==previous['model_revision']
        if collecting:
            assert plan['split']=='train' and len(plan['game_ids'])==2 and plan['sample_branches']
            assert not set(plan['game_ids'])&excluded
        else:
            assert all(plan[k]==previous[k] for k in ('data_zip_sha256','seed','modes','split','environment_feedback'))
        return plan

    work=[('eval-step16',i) for i in range(46)]+[('collect-m1',i) for i in range(80)]
    mode=sys.argv[1] if len(sys.argv)>1 else 'both'
    if mode not in ('both','eval-step16','collect-m1'):
        raise SystemExit('Expected both, eval-step16, or collect-m1')
    with ThreadPoolExecutor(max_workers=16) as executor:
        results=list(executor.map(prepare,(job for job in work if mode=='both' or job[0]==mode)))
    ids=[t for plan in results if plan['split']=='train' for t in plan['game_ids']]
    if ids:
        assert len(set(ids))==len(ids)==160
        assert set(Counter(t.split('-',1)[0] for t in ids).values())=={40}
        write(ROOT/'collection-cohort.json',{'split':'train','seed':17,'excluded':len(excluded),'task_ids':ids,
                                            'm1_sha256':read(m1)['sha256'],'max_branches':16})
    print('Prepared',len(results),'shards',len(ids),'fresh train tasks',flush=True)


if __name__=='__main__':
    main()
