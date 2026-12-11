"""Matched DF M1, four physical cards and unchanged logical draws/updates."""
import argparse,json,os,runpy,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);p.add_argument('--rank',type=int,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_data import freeze_manifest
    from dormant_kv.benchmark_decision_focused import POOL_SHA,VARIANT
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/bfcl-thinking-action-focused-v1')
    original=json.loads((base/'specs/m1.json').read_text());spec=json.loads(os.environ['MODERN_DF_SPEC'])
    if not 0<=a.rank<4 or spec['group']!='m1' or spec['experiment_variant']!=VARIANT or spec['pool_manifest']['sha256']!=POOL_SHA:raise ValueError('Wrong world4 recipe')
    if {k:v for k,v in spec.items()if k not in('output','infrastructure_recovery')}!={k:v for k,v in original.items()if k!='output'}:raise ValueError('Scientific recipe changed')
    proof=json.loads(os.environ['MODERN_DF_WORLD4_SMOKE'])
    if len(proof)!=4 or {r['rank']for r in proof}!={0,1,2,3}or not all(r['passed']and r['world_size']==4 and max(r['gradient_max_abs_errors'])<=1e-5 for r in proof):raise ValueError('Four-card logical gradient smoke required')
    root=base/'training/m1-world4-recovery-v3'
    if Path(spec['output'])!=root:raise ValueError('World4 output escaped fixed recovery namespace')
    spec['output']=str(root/f'rank{a.rank}')
    os.environ['MODERN_LOGICAL_DISTRIBUTION']=json.dumps({'root':str(root/'communication'),'rank':a.rank,'world':4})
    file=base/'specs'/f'm1-world4-recovery-v3-r{a.rank}.json';freeze_manifest(file,spec)
    sys.argv=['modern_train_benchmark.py','--code-root',str(a.code_root),'--spec',str(file)]
    runpy.run_path(str(Path(__file__).resolve().with_name('modern_train_benchmark.py')),run_name='__main__')

if __name__=='__main__':main()
