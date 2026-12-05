"""Group only unsubmitted collection games in pairs so each worker loads one copy of Qwen."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root=Path(__file__).parent
wave=root/'collect-wave1'
backup=root/'wave1-unsubmitted-original'
backup.mkdir(exist_ok=False)
plans=sorted(wave.glob('w*/plan.json'))
old={task for p in plans for task in json.loads(p.read_text())['game_ids']}
assert len(old)==192 and len(plans)==192
pending=[p for p in plans if not (p.parent/'submission.log').exists()]
assert all(not (p.parent/'receipt.json').exists() for p in pending)
# Pair adjacent games within each task family whenever possible.
for i in range(0,len(pending)-1,2):
    first,second=pending[i:i+2]
    a,b=(json.loads(p.read_text()) for p in (first,second))
    assert all(a[key]==b[key] for key in ('split','stage','seed','families','modes','max_branches','dependencies_sha256'))
    a_zip=first.parent/'bundle/alfworld-games.zip'
    b_zip=second.parent/'bundle/alfworld-games.zip'
    tmp=a_zip.with_suffix('.new')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as output:
        for path,plan in [(a_zip,a),(b_zip,b)]:
            with ZipFile(path) as archive:
                names=archive.namelist()
                assert names==[f'train/{plan["game_ids"][0]}/game.tw-pddl']
                for name in names: output.writestr(name,archive.read(name))
    original=backup/first.parent.name
    original.mkdir()
    (original/'plan.json').write_bytes(first.read_bytes())
    spec_path=first.parent/'bundle/alfworld-run.json'
    (original/'alfworld-run.json').write_bytes(spec_path.read_bytes())
    a_zip.rename(original/'alfworld-games.zip')
    tmp.rename(a_zip)
    a['game_ids']+=b['game_ids']
    a['data_zip_sha256']=hashlib.sha256(a_zip.read_bytes()).hexdigest()
    first.write_text(json.dumps(a,indent=2)+'\n')
    spec=json.loads(spec_path.read_text()); spec['game_ids']=a['game_ids']
    spec_path.write_text(json.dumps(spec,indent=2)+'\n')
    second.parent.rename(backup/second.parent.name)
actual=[task for p in wave.glob('w*/plan.json') for task in json.loads(p.read_text())['game_ids']]
assert len(actual)==len(set(actual))==192 and set(actual)==old
print(f'Retained {len(plans)-len(pending)} previously submitted workers and grouped {len(pending)} pending games into {(len(pending)+1)//2} workers.')
