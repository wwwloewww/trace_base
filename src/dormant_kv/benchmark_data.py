"""Identity-only splits and an explicit sealed-test gate for modern benchmarks."""
import hashlib
import json
import os
import re
from pathlib import Path

FINAL_GROUPS={'Bare','Text Playbook','Unanchored KV','Unanchored LoRA',
              'Offline SFT KV','Offline SFT LoRA','Dormant LoRA','Dormant KV M1','Dormant KV M2'}


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode()


def stratified_split(strata, allocation, *, seed=17):
    """Allocate by a fixed hash of identity, never by task content or outcomes."""
    seen = set()
    result = {role: [] for role in allocation}
    for category, identifiers in sorted(strata.items()):
        if len(identifiers) != sum(allocation.values()):
            raise ValueError(f'Unexpected stratum size: {category}: {len(identifiers)}')
        if len(set(identifiers)) != len(identifiers) or seen.intersection(identifiers):
            raise ValueError('Task identities must be globally unique')
        seen.update(identifiers)
        ordered = sorted(identifiers, key=lambda task: hashlib.sha256(
            f'{seed}\0{category}\0{task}'.encode()).hexdigest())
        offset = 0
        for role, count in allocation.items():
            result[role].extend({'id': task, 'category': category}
                                for task in ordered[offset:offset + count])
            offset += count
    return {'seed': seed, 'allocation_per_stratum': allocation,
            'strata': sorted(strata), 'roles': result,
            'selection_uses_task_content': False, 'test_access': 'sealed'}


def freeze_manifest(path, manifest):
    path = Path(path)
    data = canonical(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Refusing to replace a frozen split')
    else:
        with path.open('xb') as output:
            output.write(data)
    path.chmod(0o444)
    return hashlib.sha256(data).hexdigest()


class SealedTaskStore:
    """Read only the requested role; ordinary callers cannot open test data.

    Final evaluation must supply a pre-frozen release receipt binding the exact
    split and every group's final checkpoint. This is a research access gate,
    not an OS security boundary against an administrator.
    """
    def __init__(self, root, manifest):
        self.root = Path(root)
        self.manifest = Path(manifest)
        self.split_sha256 = hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def load(self, role, *, release=None):
        manifest=json.loads(self.manifest.read_text());roles=manifest['roles']
        if role not in roles:
            raise ValueError('Unknown data role')
        if role == 'test':
            if release is None:
                raise PermissionError('Test remains sealed until all checkpoints are frozen')
            permission = json.loads(Path(release).read_text())
            groups=permission.get('final_groups',{})
            required=set(FINAL_GROUPS)
            skip=permission.get('m2_skip')
            if skip:
                minimum=40 if manifest.get('benchmark','').startswith('BFCL') else 24
                count=skip.get('strict_r2_wake_count')
                if type(count) is not int or not 0<=count<minimum or not skip.get('collection_receipt_sha256'):
                    raise PermissionError('Invalid predefined M2 skip evidence')
                required.remove('Dormant KV M2')
            if (permission.get('split_sha256') != self.split_sha256
                    or permission.get('all_final_checkpoints_frozen') is not True
                    or permission.get('dev_engineering_checks_passed') is not True
                    or not isinstance(groups,dict) or set(groups)!=required
                    or any(not isinstance(v,str) or not re.fullmatch(r'[0-9a-f]{64}',v) for v in groups.values())):
                raise PermissionError('Invalid blind-test release receipt')
        # This file is never opened on a denied request.
        path = self.root / (role + '.jsonl')
        rows=[json.loads(line) for line in path.read_text().splitlines() if line]
        actual=[r.get('id',r.get('task',{}).get('id')) for r in rows]
        if actual!=[r['id'] for r in roles[role]]:
            raise ValueError('Task partition identities/order differ from its frozen role')
        expected={r['id']:r['category'] for r in roles[role]}
        if any('category' in r and r['category']!=expected[r['id']] for r in rows):
            raise ValueError('Task category differs from its frozen role')
        return rows
