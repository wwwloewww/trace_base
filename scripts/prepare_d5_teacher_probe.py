"""Freeze 20 train-only failure prefixes before observing teacher corrections."""
import argparse
import hashlib
import json
from pathlib import Path
from trace_base.retail import Retail


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=Path("runs/diag-d5/teacher-probe-v2"));args=parser.parse_args()
    root = Path('runs/diag-d5/skill-labels-v1')
    summary = json.loads((root/'summary.json').read_text())
    assert summary['complete'] and summary['episodes'] == 108
    labels = {}
    for path in sorted(root.glob('*/labels.json')):
        report = json.loads(path.read_text())
        for row in report['turns']:
            labels[(report['source'], row['message_index'])] = row
    candidates = [json.loads(line) for line in Path('runs/diag-d5/turn-data-v1/turn_candidates.jsonl').read_text().splitlines()]
    adapter = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json')
    selected = []
    for skill in ('A', 'B'):
        eligible = [r for r in candidates if labels[(r['source'], r['message_index'])][skill]['label'] == 'fail']
        # Fixed hash ordering, at most one turn per task per skill. No selection
        # based on whether the teacher later succeeds or produces short output.
        eligible.sort(key=lambda r: hashlib.sha256(('d5-probe-v1:'+skill+':'+r['id']).encode()).hexdigest())
        seen = set()
        for row in eligible:
            if row['task_id'] in seen:
                continue
            seen.add(row['task_id'])
            assert row['split'] == 'train_demo'
            assert hashlib.sha256(Path(row['source']).read_bytes()).hexdigest() == row['source_sha256']
            adapter.reset(row['task_id'], row['seed'], split='train_demo')
            verdict = labels[(row['source'], row['message_index'])][skill]
            rules = Path(f'manifests/diag_d5/skill_{skill.lower()}.md').read_text()
            teacher_system = row['student_system'] + '\n\n' + rules + '\n\nCorrection guidance for this decision: ' + verdict['hindsight'] + '\n\nReason naturally using only conversation and tool evidence. In your <think> reasoning, never mention hindsight, hints, rules, packages, correction guidance, or privileged instructions. Produce the corrected next action in the usual format.'
            selected.append({**row, 'probe_id': f"probe-{skill}-{len(seen):02d}", 'skill': skill,
                'hindsight': verdict['hindsight'], 'label_evidence': verdict,
                'rules': rules, 'tools': adapter.visible_context()['tools'],
                'teacher_messages': [{'role':'system','content':teacher_system}]+row['messages'],
                'student_messages': [{'role':'system','content':row['student_system']}]+row['messages'],
                'sampling_seed': int(hashlib.sha256(('teacher:'+skill+row['id']).encode()).hexdigest()[:8],16)})
            if len(seen) == 10:
                break
        assert len(seen) == 10, 'insufficient distinct tasks'
    output = args.output; output.mkdir(exist_ok=True)
    payload = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected)
    path = output/'inputs.jsonl'
    if path.exists() and path.read_text() != payload:
        raise ValueError('frozen probe changed')
    path.write_text(payload)
    meta = {'rows':len(selected),'per_skill':{'A':10,'B':10},'selection':'fixed sha256 order, one turn per task per skill',
        'sha256':hashlib.sha256(payload.encode()).hexdigest(),'split':'train_demo',
        'generation':{'enable_thinking':True,'temperature':0.6,'top_p':0.95,'top_k':20,'max_new_tokens':4096},
        'status':'inputs_frozen; teacher generation and correction verification pending'}
    (output/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta))

if __name__ == '__main__':
    main()
