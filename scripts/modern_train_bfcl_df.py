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
    suffix=''
    if spec.get('infrastructure_recovery'):
        recovery=spec['infrastructure_recovery'];original=json.loads((base/'specs/m1.json').read_text())
        if (spec['group']!='m1' or recovery['failed_control_archive_sha256']!='44ba95b7e8b98f734226573cc15fdaf265dade1d4235c21c15a6fba7c43c1dce'
                or {k:v for k,v in spec.items()if k not in('output','infrastructure_recovery')}!={k:v for k,v in original.items()if k!='output'}):
            raise ValueError('Infrastructure recovery changed the scientific recipe')
        old=base/'training/m1'
        if (old/'completed.json').exists():raise ValueError('Original M1 completed; do not retrain')
        if Path(spec['output'])!=base/'training/m1-clean9-recovery-v2':raise ValueError('Unexpected recovery output')
        from modern_collect_bfcl import archive_chunk,write
        archive=base/'failure-archives/m1-original-partial.tar.gz';archive.parent.mkdir(exist_ok=True)
        receipt=archive_chunk(old,[f for f in old.iterdir()if f.is_file()],archive,json.loads(os.environ['MODERN_DF_FAILURE_ARCHIVE']))
        write(Path(os.environ['TRACE_JOB_OUTPUT'])/'failed-training-archived.json',{'original_partial_archive':receipt,'restart_from_initialization':True,'scientific_recipe_changed':False})
        suffix='-clean9-recovery-v2'
    elif Path(spec['output'])!=base/'training'/spec['group']:raise ValueError('DF output path changed')
    file=base/'specs'/(spec['group']+suffix+'.json');freeze_manifest(file,spec)
    sys.argv=['modern_train_benchmark.py','--code-root',str(a.code_root),'--spec',str(file)]
    runpy.run_path(str(Path(__file__).resolve().parent/'modern_train_benchmark.py'),run_name='__main__')


if __name__=='__main__':main()
