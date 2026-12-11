"""Materialize only the independent DF recipe, then use the shared trainer."""
import argparse,json,os,runpy,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_decision_focused import GROUPS,POOL_SHA,VARIANT
    from dormant_kv.benchmark_data import freeze_manifest
    spec=json.loads(os.environ['MODERN_DF_SPEC'])
    if spec.get('experiment_variant')!=VARIANT or spec['group']not in GROUPS or spec['pool_manifest']['sha256']!=POOL_SHA:raise ValueError('Wrong DF specification')
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/bfcl-thinking-action-focused-v1')
    if Path(spec['output'])!=base/'training'/spec['group']:raise ValueError('DF output path changed')
    file=base/'specs'/(spec['group']+'.json');freeze_manifest(file,spec)
    sys.argv=['modern_train_benchmark.py','--code-root',str(a.code_root),'--spec',str(file)]
    runpy.run_path(str(Path(__file__).resolve().parent/'modern_train_benchmark.py'),run_name='__main__')


if __name__=='__main__':main()
