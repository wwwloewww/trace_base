"""Restart the resource-failed M1 from identical initialization in a new directory."""
import argparse
import copy
import json
import os
import runpy
import sys
from pathlib import Path


def recovery_spec(original,original_sha,proof):
    if (original.get('benchmark')!='bfcl' or original.get('group')!='m1'
            or original['pool_manifest']['sha256']!='ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c'
            or original['base_selection']['sha256']!='265a621ae153ebb0a708e8252beff9bd5c7fcdd4b12da4667441f7d3cb66ed06'):
        raise PermissionError('Only the known resource-failed M1 can use this recovery')
    failed=proof['failed_control_receipt'];partial=proof['failed_partial_archive']
    if (failed.get('exit_code')!=1 or failed.get('full_oss_readback_verified') is not True
            or failed.get('archive_sha256')!='f5d1ab5603a104f05bd55989ea83c24a818b7b023252f41d3cd107063edfb36f'
            or partial.get('full_oss_readback_verified') is not True
            or partial.get('sha256')!='c1a5e4428c720a7941f6653727a6294c1bfb2a5c5186c399507f6cf5e2d5ebfa'):
        raise PermissionError('The original failed attempt and partial logs must be fully archived')
    result=copy.deepcopy(original);result['output']=str(Path(original['output']).with_name('m1-oom-recovery-v2'))
    result['infrastructure_recovery']={'cause':'CUDA OOM with four retired project services using 67.61 GiB',
        'original_spec_sha256':original_sha,'original_output':original['output'],
        'failed_control_archive_sha256':failed['archive_sha256'],'failed_partial_archive_sha256':partial['sha256'],
        'restart_from_initialization':True,'scientific_parameters_changed':False,'generation_seeds_changed':False}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--original-spec',type=Path,required=True);p.add_argument('--original-spec-sha256',required=True);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write
    from dormant_kv.benchmark_data import freeze_manifest
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/training/bfcl')
    if not a.original_spec.is_relative_to(base) or sha(a.original_spec)!=a.original_spec_sha256:raise ValueError('Original training spec changed')
    original=json.loads(a.original_spec.read_text())
    if (Path(original['output'])/'completed.json').exists():raise ValueError('Original attempt completed; do not retrain')
    spec=recovery_spec(original,a.original_spec_sha256,json.loads(os.environ['MODERN_M1_RECOVERY_PROOF']))
    import torch
    free,total=torch.cuda.mem_get_info()
    if free<110*1024**3:raise RuntimeError('Recovery requires at least 110 GiB actually free on its allocated GPU')
    file=a.original_spec.parent/'m1-oom-recovery-v2-spec.json';fingerprint=freeze_manifest(file,spec)
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'training-recovery-prepared.json',{'passed':True,'spec':str(file),
        'spec_sha256':fingerprint,'output':spec['output'],'free_GPU_bytes':free,'total_GPU_bytes':total,
        'restart_from_initialization':True,'scientific_parameters_changed':False,'expected_updates':46})
    sys.argv=['modern_train_benchmark.py','--code-root',str(a.code_root),'--spec',str(file)]
    runpy.run_path(str(Path(__file__).resolve().parent/'modern_train_benchmark.py'),run_name='__main__')


if __name__=='__main__':main()
