"""Collect A's newly reassigned R2 games with its frozen M1, one game/job."""
import fcntl, hashlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'scripts'))
from cross_model_control import RUN, asset, publish, collect, mailboxes, oss_json, SlotBusyError, slot_ready
from cross_model_r2_extension import extension
from build_cross_model_pools import candidates

REMOTE = '/workspace/trace-base-closure-cuda'; CROSS = REMOTE + '/cross'
def read(path): return json.loads(path.read_text())
def write(path, value):
    pending = path.with_suffix('.pending'); pending.write_text(json.dumps(value, indent=2) + '\n'); pending.replace(path)
def plans(): return [(f, read(f)) for f in (RUN / 'jobs').glob('*/plan.json')]


def main():
    lock = (RUN / 'r2-extension-collection.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(RUN / 'r2-extension-collection-pid.json', {'pid': os.getpid()})
    protocol = read(RUN / 'protocol.json'); manifest = extension('A', protocol); assert manifest
    parent = read(RUN / 'checkpoints/A-m1.json')['asset']; checkpoint = 'checkpoints/A-m1.safetensors'
    cached = None; snapshot = None; last = None
    while True:
        entries = plans()
        for f,p in entries:
            if p['id'].startswith('cross-a-collect-r2x-') and not (f.parent / 'retrieval.json').exists(): collect(f)
        signature = tuple(sorted(f.parent.name for f,p in entries if p['id'].startswith('cross-a-collect-r2') and (f.parent / 'retrieval.json').exists()))
        if signature != cached: snapshot = candidates('A', 2); cached = signature
        wakes, anchors, sources, tasks = snapshot; assert tasks <= set(manifest['train_r2_order'])
        active = [p for f,p in entries if p['id'].startswith('cross-a-collect-r2x-') and not (f.parent / 'retrieval.json').exists()]
        exhausted = tasks == set(manifest['train_r2_order']); target = len(wakes) >= 60
        complete = (target or exhausted) and not active
        state = {'model': 'A', 'phase': 'collection_complete' if complete else 'collecting',
                 'completed_train_games': len(tasks), 'verified_unique_flips': len(wakes),
                 'all_available_R2_games': manifest['all_R2_count'], 'all_available_R2_exhausted': exhausted,
                 'effective_R1_count': manifest['effective_R1_count'], 'target_flips': 60,
                 'R1_R2_overlap': 0, 'train_eval_overlap': 0, 'time': time.time(), 'new_GPU_submissions': 0}
        write(RUN / 'A-r2-extension-status.json', state)
        key = (len(tasks), len(wakes), complete)
        if key != last: print(json.dumps(state), flush=True); last = key
        if complete: return
        if not target:
            assigned = {x for _,p in entries if p['id'].startswith('cross-a-collect-r2x-') for x in p['spec']['items']}
            pending = [x for x in manifest['extra_train_order'] if x not in tasks and x not in assigned]
            for slot in (1, 2, 5):
                if not pending: break
                entries = plans(); state = oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
                if not slot_ready(slot, state, entries): continue
                task = pending[0]; identity = 'cross-a-collect-r2x-dyn-' + hashlib.sha256(task.encode()).hexdigest()[:20] + '-v1'
                spec = {'id': identity, 'model': 'A', 'model_revision': protocol['models']['A']['revision'],
                        'operation': 'collect', 'carrier': 'kv', 'checkpoint': CROSS + '/' + checkpoint,
                        'checkpoint_sha256': parent['sha256'], 'split': 'train', 'items': [task],
                        'stage': 'authorized expanded R2', 'extension_protocol_sha256': manifest['frozen_protocol_asset']['sha256']}
                file = RUN / 'specs' / (identity + '.json'); write(file, spec)
                try:
                    publish(slot, identity, {'cross/specs/' + file.name: asset(file), 'cross/' + checkpoint: parent},
                            [REMOTE + '/.venv/bin/python', CROSS + '/runtime/cross_model_client.py', '--root', CROSS, '--model', 'A', '--spec', CROSS + '/specs/' + file.name],
                            timeout=172800, spec=spec)
                    pending.pop(0); print(json.dumps({'model': 'A', 'slot': slot, 'one_game_dispatched': identity}), flush=True)
                except (SlotBusyError, __import__('oss2').exceptions.RequestError): continue
        time.sleep(5)


if __name__ == '__main__': main()
