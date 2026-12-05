"""Summarize only the completed, task-isolated MI308X baseline."""
from collections import Counter,defaultdict
from pathlib import Path
import datetime,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main():
 root=ROOT/'runs/diag-d5/mi308x';paths=sorted((root/'baseline-results/d2-4/a').glob('diag-*.json'))
 rows=[json.loads(p.read_text()) for p in paths]
 design=[r for r in json.loads((ROOT/'reports/diag_d2_design.json').read_text())['episodes'] if r['configuration']=='D2-4']
 expected={(r['task_id'],r['seed']) for r in design};actual=[(r['trajectory']['task_id'],r['trajectory']['seed']) for r in rows]
 assert len(rows)==60 and len(set(actual))==60 and set(actual)==expected
 assert all(r['trajectory']['benchmark_score'] in (0,1) for r in rows)
 task=defaultdict(list)
 for r in rows:task[r['trajectory']['task_id']].append(r['trajectory']['benchmark_score'])
 assert len(task)==20 and all(len(v)==3 for v in task.values())
 means=np.array([sum(task[k])/3 for k in sorted(task)])
 rng=np.random.default_rng(20261203);boot=means[rng.integers(0,20,size=(100000,20))].mean(axis=1);ci=np.quantile(boot,[.025,.975]).tolist()
 counts=Counter(str(r['episode']['termination']) for r in rows)
 errors=Counter(str(e) for r in rows for e in r['episode']['errors'])
 summary={'checked_at':datetime.datetime.now().astimezone().isoformat(),'scope':'MI308X_Bare_thinking_validation_baseline','completed':60,'tasks':20,'seeds':[101,102,103],'successes':sum(r['trajectory']['benchmark_score'] for r in rows),'success_rate':float(means.mean()),'cluster_bootstrap_95_ci':ci,'bootstrap_draws':100000,'bootstrap_seed':20261203,'cluster_unit':'task_id, keeping all 3 seeds together','termination_counts':dict(counts),'error_counts':dict(errors),'per_task_scores':dict(task),'unscored':0,'paired_comparison':None,'paired_note':'No MI308X treatment is compared yet; McNemar and paired wins/losses apply to future MI308X treatment against this frozen baseline. Historical A100 results excluded.','independent_test_read':False}
 (root/'baseline-summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
 text=f'''# MI308X Bare thinking baseline\n\nCompleted 60/60 validation episodes: 20 tasks × 3 seeds. Success: {summary['successes']}/60 ({summary['success_rate']:.2%}); task-cluster bootstrap 95% CI [{ci[0]:.2%}, {ci[1]:.2%}] (100,000 draws, seed 20261203). All 60 have benchmark scores.\n\nFrozen Qwen3-8B, BF16, native SDPA math, 4096-token thinking budget, sampling 0.6/0.95/20, original frozen first-user openings; S1 Qwen3.8-Flash no-thinking simulator and Qwen4-Max xhigh judge. Twelve independently loaded single-card MI308X workers, five disjoint episodes each.\n\nTermination counts: `{json.dumps(dict(counts),ensure_ascii=False)}`.\n\nError counts: `{json.dumps(dict(errors),ensure_ascii=False)}`.\n\nThis is the MI308X-only control for future D5 paired comparisons. No A100 score enters this summary. Paired wins/losses, exact McNemar p and paired task-cluster CI are deferred until a MI308X treatment result exists. Independent test data were not read.\n\nMachine-readable summary: `runs/diag-d5/mi308x/baseline-summary.json`. Episode results: `runs/diag-d5/mi308x/baseline-results/d2-4/a/`. Full launch receipts and per-worker evidence: `runs/diag-d5/mi308x/baseline/`.\n'''
 (ROOT/'reports/diag_d5_mi308x_baseline.md').write_text(text);print(json.dumps({k:v for k,v in summary.items() if k!='per_task_scores'},ensure_ascii=False))
if __name__=='__main__':main()
