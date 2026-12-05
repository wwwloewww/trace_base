"""Expand frozen failure candidates without changing the 32B probe prompt."""
import hashlib
import json
from pathlib import Path
import shutil
from trace_base.retail import Retail


def main():
    root = Path('runs/diag-d5/teacher-full-32b-v1')
    root.mkdir(exist_ok=True)
    probe = Path('runs/diag-d5/teacher-probe-32b-v1')
    old = {(r['skill'], r['id']): r for r in map(json.loads, (probe/'inputs.jsonl').read_text().splitlines())}
    adapter = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json')
    rows = []
    reused = []
    for source in map(json.loads, Path('runs/diag-d5/distillation-candidates-v1/failures.jsonl').read_text().splitlines()):
        skill = source['skill']
        assert source['split'] == 'train_demo'
        key = (skill, source['id'])
        if key in old:
            row = old[key]
            (root/'outputs').mkdir(exist_ok=True)
            shutil.copyfile(probe/'outputs'/(row['probe_id']+'.json'), root/'outputs'/(row['probe_id']+'.json'))
            reused.append(row['probe_id'])
        else:
            adapter.reset(source['task_id'], source['seed'], split='train_demo')
            rules = Path(f'manifests/diag_d5/skill_{skill.lower()}.md').read_text()
            system = source['student_system'] + '\n\n' + rules + '\n\nCorrection guidance for this decision: ' + source['hindsight'] + '\n\nReason naturally using only conversation and tool evidence. In your <think> reasoning, never mention hindsight, hints, rules, packages, correction guidance, or privileged instructions. Produce the corrected next action in the usual format.'
            row = {**source, 'probe_id': f'probe-full-{skill}-{len(rows):04d}', 'rules': rules,
                   'tools': adapter.visible_context()['tools'],
                   'teacher_messages': [{'role': 'system', 'content': system}]+source['messages'],
                   'student_messages': [{'role': 'system', 'content': source['student_system']}]+source['messages'],
                   'sampling_seed': int(hashlib.sha256(('teacher:'+skill+source['id']).encode()).hexdigest()[:8],16)}
        rows.append(row)
    payload = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    path = root/'inputs.jsonl'
    if path.exists() and path.read_text() != payload:
        raise ValueError('frozen full teacher inputs changed')
    path.write_text(payload)
    pending = [r for r in rows if r['probe_id'] not in reused]
    (root/'pending-inputs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in pending))
    manifest = {'teacher': 'Qwen/Qwen3-32B', 'rows': len(rows), 'reused_probe_outputs': reused,
                'pending_generation': len(pending), 'sha256': hashlib.sha256(payload.encode()).hexdigest(),
                'acceptance': 'individual valid correction, no meta leak, no uncertainty',
                'probe_accepted': 7, 'probe_total': 20, 'aggregate_32b_gate': 'not specified by user'}
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
