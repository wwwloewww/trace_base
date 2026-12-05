"""Export only individually accepted full-thinking targets for logit caching."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--kind', choices=['failure', 'anchor'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    inputs = {r['probe_id']: r for r in map(json.loads, (root/'inputs.jsonl').read_text().splitlines())}
    rows = []
    for verdict_file in sorted((root/'judgments').glob('*/verdict.json')):
        verdict = json.loads(verdict_file.read_text())
        if not verdict.get('accepted'):
            continue
        probe_id = verdict_file.parent.name
        row = inputs[probe_id]
        generation_file = root/'outputs'/(probe_id+'.json')
        generated = json.loads(generation_file.read_text())
        assert row['split'] == 'train_demo'
        assert verdict['action_valid'] is True and verdict['uncertain'] is False
        if args.kind == 'failure':
            assert verdict['correction_effective'] is True and verdict['meta_leak'] is False
        assert generated['generation']['finish_reason'] == 'stop'
        assert generated['generation']['token_ids'] and generated['teacher_input_ids']
        assert generated['prompt_has_open_think'] or '<think>' in generated['full_thinking_and_action']
        assert '</think>' in generated['full_thinking_and_action']
        if args.kind == 'failure':
            assert row['student_messages'] == [{'role': 'system', 'content': row['student_system']}] + row['messages']
        rows.append({'probe_id': probe_id, 'id': row['id'], 'kind': args.kind,
                     'skill': row['skill'], 'split': 'train_demo',
                     'teacher_input_ids': generated['teacher_input_ids'],
                     'target_ids': generated['generation']['token_ids'],
                     'teacher_messages': row['teacher_messages'] if args.kind == 'failure' else row['student_messages'],
                     'student_messages': row['student_messages'], 'tools': row['tools'],
                     'teacher_identity': generated.get('teacher_identity', {'model_id': generated.get('model_id')}),
                     'generation_sha256': sha(generation_file), 'verdict_sha256': sha(verdict_file),
                     'source_root': str(root), 'full_thinking_supervision': True})
    payload = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_text() != payload:
        raise ValueError('cache inputs changed; create a new version instead of overwriting')
    args.output.write_text(payload)
    print(json.dumps({'accepted': len(rows), 'candidate_count': len(inputs),
                      'kind': args.kind, 'sha256': hashlib.sha256(payload.encode()).hexdigest()}))


if __name__ == '__main__':
    main()
