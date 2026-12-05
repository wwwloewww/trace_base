"""Paired binary D2 outcomes; task-cluster bootstrap retains all three seeds."""
import argparse
import json
import math
import random
from pathlib import Path


def comparison(left, right, *, draws=20000, seed=20261202):
    if left.keys() != right.keys() or not left:
        raise ValueError('comparison requires identical nonempty task-seed sets')
    if any(v not in (0, 1) for v in [*left.values(), *right.values()]):
        raise ValueError('McNemar requires binary task success')
    wins = sum(right[k] > left[k] for k in left)
    losses = sum(right[k] < left[k] for k in left)
    discordant = wins + losses
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses)+1)) / 2**discordant) if discordant else 1.
    tasks = sorted({k[0] for k in left})
    deltas = [sum(right[k]-left[k] for k in left if k[0] == task) /
              sum(k[0] == task for k in left) for task in tasks]
    rng = random.Random(seed)
    samples = sorted(sum(rng.choice(deltas) for _ in tasks)/len(tasks) for _ in range(draws))
    def quantile(q):
        x=(draws-1)*q;lo=int(x);hi=min(lo+1,draws-1)
        return samples[lo]+(samples[hi]-samples[lo])*(x-lo)
    return {'right_wins':wins,'right_losses':losses,'ties':len(left)-discordant,
            'paired_count':len(left),'independent_tasks':len(tasks),
            'right_minus_left':sum(deltas)/len(deltas),
            'mcnemar_exact_two_sided_p':p,
            'task_cluster_bootstrap_95_ci':[quantile(.025),quantile(.975)],
            'bootstrap_draws':draws,'bootstrap_seed':seed,
            'mcnemar_caveat':'Exact discordant-pair binomial calculation; task-seed pairs within a task are dependent. Interpret alongside task-cluster CI.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args=parser.parse_args()
    design=json.loads(Path('reports/diag_d2_design.json').read_text())['episodes']
    expected={r['episode_id']:r for r in design}; found={}
    for root in args.roots:
        for path in Path(root).rglob('diag-d2-*.json'):
            record=json.loads(path.read_text())
            if 'trajectory' not in record: continue
            key=record['trajectory']['trajectory_id']
            if key not in expected: raise ValueError('unplanned result: '+key)
            if key in found: raise ValueError('duplicate result: '+key)
            found[key]=record
    if set(found)!=set(expected):
        raise ValueError(f'full report requires 240 unique results; found {len(found)}')
    arms={arm:{} for arm in ('D2-1','D2-2','D2-4','D2-5')}
    for key,r in expected.items():
        t=found[key]['trajectory'];score=t['benchmark_score']
        if score is None: raise ValueError('unscored infrastructure failure: '+key)
        if str(t['task_id'])!=r['task_id'] or t['seed']!=r['seed']:raise ValueError('task-seed mismatch')
        arms[r['configuration']][(r['task_id'],r['seed'])]=score
    for values in arms.values():
        if len(values)!=60 or len({k[0] for k in values})!=20:raise ValueError('incomplete task clusters')
    pairs=[('D2-1','D2-2'),('D2-4','D2-5'),('D2-1','D2-4'),('D2-2','D2-5'),('D2-1','D2-5')]
    report={'scope':'20 validation tasks x 3 seeds; independent test untouched',
            'arms':{a:{'successes':sum(v.values()),'n':len(v),'rate':sum(v.values())/len(v)} for a,v in arms.items()},
            'comparisons':{b+' vs '+a:comparison(arms[a],arms[b]) for a,b in pairs}}
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
