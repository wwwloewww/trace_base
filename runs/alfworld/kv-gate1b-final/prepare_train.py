"""Package the verified single-family cohorts using the frozen v2b recipe."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).parent
for family in sys.argv[1:]:
    source_manifest=root/'freeze-manifest.json'
    if not source_manifest.is_file():
        source_manifest=root/f'freeze-manifest-{family.lower()}.json'
    manifest=json.loads(source_manifest.read_text())
    info=manifest['families'][family]
    source=root/'frozen'/f'{family.lower()}.jsonl'
    data=source.read_bytes()
    assert hashlib.sha256(data).hexdigest()==info['sha256']
    rows=list(map(json.loads,data.splitlines()));assert len(rows)==info['frozen_examples']
    assert all(r['family']==family for r in rows) and 30<=len(rows)<=50
    folder=root/f'train-{family.lower()}'/'w00'
    command=[sys.executable,'scripts/nebula/prepare_alfworld_lora.py','--run-id',f'trace-alfworld-kv-final-train-{family.lower()}',
             '--run-dir',str(folder),'--inputs',str(source),'--mode','no-think','--seed','17','--kv-residual',
             '--family',family,'--slots','32','--learning-rate','2e-3','--updates','16','--warmup-steps','3',
             '--min-lr-ratio','.1','--save-steps','8','16','--input-sha256',info['sha256']]
    if not (folder/'plan.json').is_file(): subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
    p=json.loads((folder/'plan.json').read_text()); assert p['family']==family and p['input_sha256']==info['sha256']
    print(family,len(rows),info['sha256'])
