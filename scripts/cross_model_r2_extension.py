"""Explicit A-only role reassignment after the original R2 cohort exhausted."""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'scripts'))
from cross_model_control import RUN


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_roles(protocol, r1_extension, used_r1):
    used = set(used_r1); authorized = r1_extension['train_r1_order']
    original_r2 = protocol['train_r2_order']
    evaluation = set().union(*(set(x['task_ids']) for x in protocol['eval'].values()))
    assert used and used <= set(authorized)
    assert len(set(authorized)) == len(authorized)
    assert len(set(original_r2)) == len(original_r2) and len(original_r2) >= 256
    assert not set(authorized) & (set(original_r2) | evaluation)
    assert not set(original_r2) & evaluation
    extra = [x for x in authorized if x not in used]
    effective_r1 = [x for x in authorized if x in used]
    r2 = original_r2 + extra
    assert not set(effective_r1) & set(r2) and not set(r2) & evaluation
    assert set(effective_r1) | set(r2) == set(authorized) | set(original_r2)
    return {'model': 'A', 'enabled': True,
        'authorization': '2026-12-08 explicit user: reassign remaining unused R1 candidates to R2 and continue to target60',
        'effective_train_r1_order': effective_r1, 'train_r2_order': r2, 'extra_train_order': extra,
        'effective_R1_count': len(effective_r1), 'original_R2_count': len(original_r2),
        'extra_R2_count': len(extra), 'all_R2_count': len(r2),
        'R1_R2_overlap': 0, 'train_eval_overlap': 0, 'target_flips': 60,
        'training_minimum_unchanged': 60, 'collection_seed': 101,
        'R1_pool_frozen_no_further_R1_collection': True,
        'extra_order': 'unchanged order of unused games in the frozen original R1 candidate manifest',
        'B_protocol_changed': False}


def extension(model, protocol=None):
    if model != 'A': return None
    path = RUN / 'A-r2-extension.json'
    if not path.exists(): return None
    value = read(path); frozen = RUN / 'A-r2-extension-frozen.json'
    assert value['model'] == 'A' and value['enabled']
    assert sha(frozen) == value['frozen_protocol_asset']['sha256']
    assert {k:v for k,v in value.items() if k != 'frozen_protocol_asset'} == read(frozen)
    r1 = value['effective_train_r1_order']; r2 = value['train_r2_order']
    assert len(set(r1)) == len(r1) == value['effective_R1_count']
    assert len(set(r2)) == len(r2) == value['all_R2_count']
    assert not set(r1) & set(r2)
    if protocol is not None:
        assert r2[:len(protocol['train_r2_order'])] == protocol['train_r2_order']
        evaluation = set().union(*(set(x['task_ids']) for x in protocol['eval'].values()))
        assert not (set(r1) | set(r2)) & evaluation
        assert sha(RUN / 'pools/A/r1/manifest.json') == value['frozen_R1_pool_manifest_sha256']
    return value


def prepare():
    from cross_model_extension import extension as r1_extension
    from build_cross_model_pools import candidates
    from cross_model_control import asset
    protocol = read(RUN / 'protocol.json')
    if (RUN / 'A-r2-extension.json').exists(): return extension('A', protocol)
    _, _, _, used = candidates('A', 1)
    _, _, _, original_r2 = candidates('A', 2)
    assert original_r2 == set(protocol['train_r2_order'])
    original_extension = r1_extension('A', protocol)
    value = plan_roles(protocol, original_extension, used)
    assert value['effective_R1_count'] == 1778 and value['extra_R2_count'] == 421 and value['all_R2_count'] == 677
    value['frozen_R1_pool_manifest_sha256'] = sha(RUN / 'pools/A/r1/manifest.json')
    value['official_extra_games_asset'] = original_extension['games_asset']
    installed = {}
    for slot in (1, 2, 5):
        receipt = read(RUN / f'jobs/slot{slot:02d}-cross-a-extra-train-install-v1/retrieval.json')
        assert receipt['exit_code'] == 0 and receipt['full_oss_readback_verified']
        installed[f'slot{slot:02d}'] = receipt['archive_sha256']
    value['prior_official_games_install_archive_sha256'] = installed
    # Freeze every role before any new R2 rollout is admitted.
    frozen = RUN / 'A-r2-extension-frozen.json'; frozen.write_text(json.dumps(value, indent=2) + '\n')
    value['frozen_protocol_asset'] = asset(frozen, frozen.name)
    (RUN / 'A-r2-extension.json').write_text(json.dumps(value, indent=2) + '\n')
    evidence = ROOT / 'evidence/alfworld/cross_model/A-r2-expansion-protocol.json'
    evidence.write_text(json.dumps({k:v for k,v in value.items() if k not in
        ('effective_train_r1_order', 'train_r2_order', 'extra_train_order')}, indent=2) + '\n')
    return value


if __name__ == '__main__':
    value = prepare(); print(json.dumps({k:value[k] for k in
        ('effective_R1_count', 'original_R2_count', 'extra_R2_count', 'all_R2_count', 'R1_R2_overlap', 'train_eval_overlap')}))
