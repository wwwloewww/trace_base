"""Build one frozen mixed training pool and the two matched Stage 3-a jobs."""

import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys


FROZEN = {
    'Clean': (49, '73720a0b185a64bafe6d332bcbaf27bc930be489d23fae1adf798e62f7ef8ec9'),
    'Heat': (43, 'b4a7b5693e1f2ece2ce254fae34e77d586c7c82d9adcb52c8ed216953bcee495'),
    'Cool': (47, '7d01847c994b6a377e2bcd2939cb23031697de17364bb822c7b5fb9822dfc6a7'),
    'PickTwo': (43, '0158dd6ae0f559b9482bfd6428fd45a702b84e17272e26d2f28fcd59060bba6f'),
}


def main():
    repo=Path(__file__).resolve().parents[2]
    runs=repo/'runs/alfworld'
    root=runs/'stage3a'
    frozen=runs/'kv-gate1b-final/frozen'
    train=repo/'work/alfworld-assets/json_2.1.1/train'
    manifest=json.loads((frozen.parent/'freeze-manifest.json').read_text())
    pool, seen = [], set()
    for family,(count,digest) in FROZEN.items():
        raw=(frozen/f'{family.lower()}.jsonl').read_bytes()
        rows=[json.loads(line) for line in raw.splitlines()]
        if hashlib.sha256(raw).hexdigest()!=digest or manifest['families'][family]['sha256']!=digest or len(rows)!=count:
            raise ValueError(f'Unexpected frozen cohort {family}')
        for row in rows:
            key=tuple(row[k] for k in ('task_id','seed','attempt','step'))
            if key in seen or row.pop('family')!=family or not (train/row['task_id']/'game.tw-pddl').is_file():
                raise ValueError('Mismatched, duplicate or non-training sample')
            seen.add(key)
            pool.append(row)
    if len(pool)!=182 or len({r['task_id'] for r in pool})!=94:
        raise ValueError('Expected the frozen 182-example, 94-task mixture')
    random.Random(17).shuffle(pool)
    raw=''.join(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n' for row in pool).encode()
    digest=hashlib.sha256(raw).hexdigest()
    root.mkdir(parents=True,exist_ok=True)
    mixed=root/'mixed-182.jsonl'
    if mixed.exists() and mixed.read_bytes()!=raw:
        raise ValueError('Existing mixed pool differs from the pinned seed and frozen data')
    mixed.write_bytes(raw)
    provenance={'split':'train','seed':17,'examples':len(pool),'unique_task_ids':94,
                'source_cohorts':{f:{'examples':n,'sha256':sha} for f,(n,sha) in FROZEN.items()},
                'input_sha256':digest,'family_field_removed':True}
    (root/'mixed-manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    for name,lr,option in (('kv','2e-3',['--kv-residual','--slots','32']),
                           ('lora','1e-4',[])):
        folder=root/f'train-{name}/w00'
        if not (folder/'plan.json').exists():
            subprocess.run([sys.executable,str(repo/'scripts/nebula/prepare_alfworld_lora.py'),
                '--run-id',f'trace-alfworld-{name}-stage3a-mixed182','--run-dir',str(folder),
                '--inputs',str(mixed),'--input-sha256',digest,'--mode','no-think','--seed','17',
                '--learning-rate',lr,'--updates','32','--epochs','2','--warmup-steps','4',
                '--min-lr-ratio','.1','--save-steps','16','32','--matched-schedule',*option],
                check=True,stdout=subprocess.DEVNULL)
        plan=json.loads((folder/'plan.json').read_text())
        bundle=Path(plan['bundle'])
        assert (bundle/'counterfactuals.jsonl').read_bytes()==raw
        assert plan['split']=='train' and plan['world_size']==8 and plan['input_sha256']==digest
    print(f'Mixed train-182 SHA-256 {digest}')


if __name__=='__main__':
    main()
