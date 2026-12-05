"""Export train-only real student prefixes for skill judging; no inferred labels."""
import hashlib
import json
from pathlib import Path
from diagnose_audit_d0 import features


def prepare(root, output):
    manifest = json.loads(Path('manifests/retail_v1.json').read_text())
    allowed = set(manifest['splits']['train_demo'])
    expected = {(t, s) for t in allowed for s in (101, 102)}
    records = {}
    for path in root.rglob('diag-d5-rollout-*.json'):
        report = json.loads(path.read_text())
        t = report['trajectory']
        key = (str(t['task_id']), t['seed'])
        if t['split'] != 'train_demo' or key not in expected or key in records:
            raise ValueError('wrong split, unexpected or duplicate trajectory')
        if t['benchmark_score'] not in (0, 1):
            raise ValueError('unscored trajectory')
        records[key] = (path, report)
    if set(records) != expected or len(expected) != 108:
        raise ValueError('requires complete 54-task two-seed collection')
    rows = []
    for key, (path, report) in sorted(records.items()):
        episode = report['episode']
        messages = episode['messages']
        evidence = features(report)
        # Every generated assistant turn is exposed to the skill judge. Do not
        # equate episode success with correctness of every intermediate action.
        for index, message in enumerate(messages):
            if message['role'] != 'assistant' or not any(m['role'] == 'user' for m in messages[:index]):
                continue
            prefix = messages[:index]
            rows.append({'id': f"{report['trajectory']['trajectory_id']}:m{index}",
                'task_id': key[0], 'seed': key[1], 'split': 'train_demo',
                'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'message_index': index, 'student_system': episode['student_system'],
                'messages': prefix, 'observed_action': message,
                'following_tool_results': list(tool_results(messages, index)),
                'episode_success': report['trajectory']['benchmark_score'] == 1,
                'episode_rule_candidates': evidence,
                'status': 'requires_skill_judge',
                'student_context_policy': 'prefix_only; no future messages or evaluator answers'})
    output.mkdir(parents=True, exist_ok=True)
    (output/'turn_candidates.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    summary = {'episodes': len(records), 'successful_episodes': sum(r['trajectory']['benchmark_score'] for _, r in records.values()),
        'turn_candidates': len(rows), 'success_episode_turn_candidates': sum(r['episode_success'] for r in rows),
        'status': 'candidate_export_only; skill-specific failure/anchor labels pending',
        'independent_test_read': False}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary))


def tool_results(messages, index):
    for message in messages[index+1:]:
        if message['role'] != 'tool':
            break
        yield message


if __name__ == '__main__':
    prepare(Path('runs/diag-d5/rollouts'), Path('runs/diag-d5/turn-data-v1'))
