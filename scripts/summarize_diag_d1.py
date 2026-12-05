"""Summarize complete D1 repeats; never fill missing/infrastructure outcomes."""
import argparse
import json
from pathlib import Path
from trace_base.evaluation import diagnostic_binary_summary


def summarize(design, root):
    output = {'stage': 'D1', 'configurations': {}, 'status': 'incomplete'}
    for mode in sorted({r['configuration'] for r in design['episodes']}):
        subsets = {rep: [r for r in design['episodes']
                         if r['configuration'] == mode and r['replicate'] == rep]
                   for rep in ('A', 'B')}
        tasks = sorted({r['task_id'] for r in subsets['A']})
        seeds = sorted({r['seed'] for r in subsets['A']})
        if len(tasks) != 20 or len(seeds) != 3 or any(len(v) != 60 for v in subsets.values()):
            raise ValueError('D1 requires two complete 20-task by 3-seed repeats per mode')
        scores, first_users, missing, unevaluated = {}, {}, [], []
        for rep, rows in subsets.items():
            scores[rep], first_users[rep] = [], {}
            for row in rows:
                path = root / mode.lower() / rep.lower() / (row['episode_id'] + '.json')
                if not path.exists():
                    missing.append(row['episode_id'])
                    continue
                report = json.loads(path.read_text())
                trajectory, episode = report['trajectory'], report['episode']
                if (report['attempt_id'] != row['episode_id'] or trajectory['split'] != 'validation'
                    or str(trajectory['task_id']) != str(row['task_id']) or trajectory['seed'] != row['seed']
                    or trajectory['producer_identity']['use_prompt']
                    or episode['identity']['judge'] != 'qwen4-max'
                    or episode['identity']['simulator'] != ('Qwen/Qwen3-8B' if mode == 'S3' else
                        'qwen4-max' if mode == 'S2' else 'qwen3.8-flash')):
                    raise ValueError('D1 identity mismatch: ' + row['episode_id'])
                if episode['evaluation'] is None or trajectory['benchmark_score'] is None:
                    unevaluated.append(row['episode_id'])
                    continue
                scores[rep].append({'task_id': row['task_id'], 'episode_seed': row['seed'],
                                    'score': trajectory['benchmark_score']})
                first_users[rep][row['task_id'], row['seed']] = next(
                    (m.get('content') for m in trajectory['messages'] if m['role'] == 'user'), None)
        result = {'scored': {k: len(v) for k, v in scores.items()},
                  'missing': missing, 'unevaluated': unevaluated}
        if not missing and not unevaluated:
            result.update(diagnostic_binary_summary(scores['A'], scores['B'], tasks, seeds))
            a, b = first_users['A'], first_users['B']
            result['first_user_match_rate'] = sum(a[k] is not None and a[k] == b[k] for k in a)/60
            result['status'] = 'numeric_complete_quality_review_pending'
        else:
            result['status'] = 'incomplete'
        output['configurations'][mode] = result
    if all(r['status'] != 'incomplete' for r in output['configurations'].values()):
        output['status'] = 'numeric_complete_quality_review_pending'
    output['limitations'] = [
        'Numeric gate is not simulator-quality approval; review ten conversations separately.',
        'Confirm thinking flags and fixed GPU type from launch manifests/API payload identities before adopting a mode.',
        'Episode McNemar assumes independent pairs; task-cluster bootstrap accounts for within-task seed correlation.']
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design', default='reports/diag_d1_design.json')
    p.add_argument('--root', default='runs/diag-d1')
    p.add_argument('--output', default='reports/diag_d1_progress.json')
    args = p.parse_args()
    result = summarize(json.loads(Path(args.design).read_text()), Path(args.root))
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'status': result['status'],
                      'scored': {k:v['scored'] for k,v in result['configurations'].items()}}))

if __name__ == '__main__':
    main()
