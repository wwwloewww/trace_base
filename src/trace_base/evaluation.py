"""Task-clustered paired validation statistics; no fabricated missing scores."""
import math
import random
from statistics import mean


def score_map(rows, tasks, episode_seeds):
    result = {}
    for row in rows:
        key = (row['task_id'], row['episode_seed'])
        score = row['score']
        if key in result:
            raise ValueError('duplicate task/episode seed')
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('missing, infrastructure or invalid score cannot become zero')
        result[key] = float(score)
    if set(result) != {(t, s) for t in tasks for s in episode_seeds}:
        raise ValueError('incomplete or nonmatching paired evaluation grid')
    return result


def paired_summary(before, after, task_ids, episode_seeds, *, bootstrap_seed=17, resamples=2000):
    if not task_ids or resamples < 100:
        raise ValueError('nonempty task group and sufficient bootstrap resamples required')
    tasks = sorted(set(task_ids))
    baseline = [mean(before[t, s] for s in episode_seeds) for t in tasks]
    candidate = [mean(after[t, s] for s in episode_seeds) for t in tasks]
    deltas = [b - a for a, b in zip(baseline, candidate)]
    rng = random.Random(bootstrap_seed)
    draws = sorted(mean(rng.choices(deltas, k=len(tasks))) for _ in range(resamples))
    def quantile(q):
        position = (len(draws) - 1) * q
        low = int(position)
        high = min(low + 1, len(draws) - 1)
        return draws[low] + (draws[high] - draws[low]) * (position - low)
    return {'unique_tasks': len(tasks), 'episodes': len(tasks) * len(episode_seeds),
            'baseline': mean(baseline), 'candidate': mean(candidate), 'delta': mean(deltas),
            'paired_task_ci95': [quantile(.025), quantile(.975)],
            'improved_tasks': sum(d > 0 for d in deltas), 'regressed_tasks': sum(d < 0 for d in deltas),
            'unchanged_tasks': sum(d == 0 for d in deltas),
            'per_task_delta': dict(zip(tasks, deltas))}


def diagnostic_binary_summary(before_rows, after_rows, tasks, seeds, *, resamples=10000):
    """Complete-grid binary paired inference; task-cluster CI, episode McNemar.

    McNemar treats episode pairs as independent; the task-cluster interval is
    reported alongside it because seeds within a task need not be independent.
    """
    if len(set(tasks)) != len(tasks) or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError('unique tasks and nonempty unique seeds required')
    before = score_map(before_rows, tasks, seeds)
    after = score_map(after_rows, tasks, seeds)
    if any(v not in (0, 1) for v in (*before.values(), *after.values())):
        raise ValueError('diagnostic success must be binary')
    wins = sum(before[k] == 0 and after[k] == 1 for k in before)
    losses = sum(before[k] == 1 and after[k] == 0 for k in before)
    discordant = wins + losses
    pvalue = (min(1.0, 2 * sum(math.comb(discordant, k)
                             for k in range(min(wins, losses) + 1)) / 2**discordant)
              if discordant else 1.0)
    result = paired_summary(before, after, tasks, seeds, resamples=resamples)
    return {**result, 'wins': wins, 'losses': losses,
            'flip_rate': discordant / len(before),
            'mcnemar_exact_two_sided_p': pvalue,
            'mcnemar_unit': 'episode_pair', 'bootstrap_unit': 'task',
            'bootstrap_seed': 17, 'bootstrap_resamples': resamples,
            'replicate_numeric_gate_pass': abs(result['delta']) <= .020000000001
                                          and discordant / len(before) <= .05,
            'replicate_gate_requires_user_simulator_quality_review': True}


def compare_validation(baseline_rows, candidate_rows_by_seed, validation_tasks, groups, config):
    """Statistical gate only; does not authorize module acceptance or test access.

    groups must be preregistered by the caller before candidate evaluation.
    E0 is one shared paired baseline, not three independent baseline samples.
    """
    tasks = set(validation_tasks)
    if len(tasks) != len(validation_tasks) or not tasks:
        raise ValueError('unique validation tasks required')
    if not {'target', 'non_target'} <= set(groups) or 'overall' in groups:
        raise ValueError('target and non_target groups required; overall is computed')
    for name, ids in groups.items():
        if len(ids) != len(set(ids)) or not set(ids) <= tasks:
            raise ValueError('invalid validation group: ' + name)
    if set(groups['non_target']) != tasks - set(groups['target']):
        raise ValueError('non_target must be the validation complement of target')
    params = config['evaluation']
    seeds = params['training_seeds']
    if set(candidate_rows_by_seed) != set(seeds) or 17 not in seeds:
        raise ValueError('all frozen training seeds including deployment seed 17 required')
    episode_seeds = params['episode_seeds']
    baseline = score_map(baseline_rows, tasks, episode_seeds)
    candidates = {seed: score_map(rows, tasks, episode_seeds) for seed, rows in candidate_rows_by_seed.items()}
    averaged = {key: mean(candidates[seed][key] for seed in seeds) for key in baseline}
    all_groups = {**groups, 'overall': sorted(tasks)}
    summaries = {str(seed): {name: paired_summary(baseline, after, ids, episode_seeds)
                            for name, ids in all_groups.items() if ids}
                 for seed, after in candidates.items()}
    average = {name: paired_summary(baseline, averaged, ids, episode_seeds)
               for name, ids in all_groups.items() if ids}
    reasons = []
    for name, ids in groups.items():
        if len(ids) < params['min_unique_tasks_per_group']:
            reasons.append('insufficient_tasks:' + name)
    for label, summary in [('seed_mean', average), ('deployment_17', summaries['17'])]:
        if not summary.get('target') or summary['target']['delta'] < params['min_target_gain']:
            reasons.append('target_gain_below_threshold:' + label)
        for name, row in summary.items():
            if row['delta'] < -params['max_group_regression']:
                reasons.append('regression:' + label + ':' + name)
    stable = all(s.get('target') and s['target']['paired_task_ci95'][0] > 0
                 for s in (average, summaries['17']))
    return {'statistical_thresholds_met': not reasons, 'reasons': reasons,
            'stable_target_improvement': bool(stable) and not reasons,
            'mean_over_training_seeds': average, 'by_training_seed': summaries,
            'baseline_unique_episodes': len(baseline), 'bootstrap_unit': 'task',
            'bootstrap_resamples': 2000, 'bootstrap_seed': 17,
            'remaining_acceptance_gates': ['preregistered_group_provenance', 'inference_budget',
                                            'artifact_identity_and_module_registration']}
