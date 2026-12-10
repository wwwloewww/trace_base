"""Continue the frozen main-four loop only after the actual final M1 is archived."""
import argparse
import concurrent.futures
import fcntl
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from cross_model_control import RUN,collect,mailboxes,oss_json,slot_ready,SlotBusyError
from modern_control import LOCAL,dispatch,capability
from run_modern_bfcl_thinking_r1 import payload,write

PREFIX='visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/main4-r2/'


def receive(pointer,name):
    if not pointer.exists():return None
    plan=Path(json.loads(pointer.read_text())['plan']);receipt=collect(plan)
    if receipt is None:return None
    if receipt['exit_code']!=0 or receipt.get('full_oss_readback_verified') is not True:
        raise RuntimeError('R2 stage failed; preserve and inspect before recovery: '+plan.parent.name)
    report=payload(plan,name)
    if report.get('passed') is False or any(report.get(k,0)!=0 for k in ('test_tasks_read','dev_tasks_read','paid_API_requests')):
        raise ValueError('R2 receipt violates its fixed role or API boundary')
    return report,receipt


def available():
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        states=dict(executor.map(lambda kv:(kv[0],oss_json(kv[1]['status_object'])),mailboxes().items()))
    entries=[(p,json.loads(p.read_text())) for p in (RUN/'jobs').glob('slot*-*/plan.json')]
    return [s for s in (6,8,9,3,4,5,2,1) if slot_ready(s,states.get(f'slot{s:02d}'),entries)]


def tick():
    result={'status':'waiting_for_final_M1','time':time.time(),'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0}
    m1=receive(LOCAL/'bfcl-main4-training-m1-job.json','training-complete.json')
    if m1 is None:return result
    parent,parent_receipt=m1
    frozen=json.loads((LOCAL/'bfcl-main4-admission-v2-status.json').read_text())['pool_audit']
    from dormant_kv.benchmark_training import logical_batches
    expected_m1_updates=len(list(logical_batches('m1',frozen['pools']['wake_r1']['rows'],epochs=frozen['r1_epochs'])))
    if (parent.get('group')!='m1' or parent.get('updates')!=expected_m1_updates or parent.get('passed') is not True
            or parent.get('final_checkpoint_only') is not True
            or parent.get('base_selection_sha256')!=frozen['base_selection']['sha256']
            or parent.get('pool_manifest_sha256')!=frozen['pool_manifest_sha256']
            or parent.get('archive',{}).get('full_oss_readback_verified') is not True):
        raise PermissionError('R2 cannot use an intermediate, different, or unarchived M1')
    gate=frozen['base_selection']['path'];parent_file=str(Path(parent['checkpoint']).parent/'completed.json')
    r1_pool=str(Path(frozen['pools']['wake_r1']['path']).parent/'pool-manifest.json')
    result.update(parent_checkpoint_sha256=parent['checkpoint_sha256'],parent_manifest=parent_file,
        parent_control_archive_sha256=parent_receipt['archive_sha256'],R2_tasks=160)
    parts=[receive(LOCAL/f'bfcl-main4-r2-collect-s{s}-job.json','collection-complete.json') for s in range(8)]
    if not all(parts):
        slots=available()
        for shard in range(8):
            pointer=LOCAL/f'bfcl-main4-r2-collect-s{shard}-job.json'
            if pointer.exists() or not slots:continue
            slot=slots.pop(0);identity=f'cross-modern-bfcl-main4-r2-s{shard}-{parent["checkpoint_sha256"][:12]}'
            try:plan=dispatch(slot,identity,'modern_collect_bfcl.py',['--prerequisites',gate,'--round','2',
                '--parent-manifest',parent_file,'--reflection-pass','0','--shard',str(shard),'--shards','8'],
                extra_env={'MODERN_COLLECTION_CHUNKS':json.dumps([capability(PREFIX+identity+f'/chunk-{i:03d}.tar.gz') for i in range(8)]),
                    'MODERN_REQUIRED_INFERENCE_FREE_GIB':'64'},
                spec={'phase':'fixed final M1 R2 collection, official main-four train_r2 only','parent_checkpoint_sha256':parent['checkpoint_sha256']},timeout=86400)
            except SlotBusyError:continue
            write(pointer,{'plan':str(plan),'parent_checkpoint_sha256':parent['checkpoint_sha256']})
        return {**result,'status':'R2_collection_running','completed_shards':sum(p is not None for p in parts),
            'submitted_shards':sum((LOCAL/f'bfcl-main4-r2-collect-s{s}-job.json').exists() for s in range(8))}
    config=json.loads((LOCAL/'bfcl-thinking-r1-config.json').read_text())
    expected={r['id'] for r in config['definition']['split']['roles']['train_r2']}
    rows=[]
    for report,_ in parts:
        if (report.get('source_role')!='train_r2' or report.get('parent_artifact_sha256')!=parent['checkpoint_sha256']
                or not all(c['full_oss_readback_verified'] for c in report['chunks'])):raise ValueError('R2 collection provenance changed')
        rows+=report['rows']
    if len(rows)!=160 or {r['task_id'] for r in rows}!=expected:raise ValueError('R2 has incomplete or duplicate tasks')
    audit_pointer=LOCAL/'bfcl-main4-r2-audit-job.json';audit=receive(audit_pointer,'pool-audit.json')
    if audit is None:
        if not audit_pointer.exists():
            for slot in available():
                identity='cross-modern-bfcl-main4-r2-audit-'+parent['checkpoint_sha256'][:12]
                try:plan=dispatch(slot,identity,'modern_finalize_bfcl_pool.py',['--prerequisites',gate,'--round','2','--through-pass','0',
                    '--parent-manifest',parent_file,'--r1-pool-manifest',r1_pool],
                    extra_env={'MODERN_POOL_ARCHIVE':json.dumps(capability(PREFIX+identity+'/frozen-pools.tar.gz'))},
                    spec={'phase':'fixed R2 pool admission at 24 strict wake'},timeout=3600)
                except SlotBusyError:continue
                write(audit_pointer,{'plan':str(plan)});break
        return {**result,'status':'R2_pool_audit_running'}
    pool=audit[0]
    if (pool.get('all_requested_passes_complete') is not True or pool.get('archive',{}).get('full_oss_readback_verified') is not True
            or pool.get('original_training_tasks')!=160 or pool.get('parent_artifact_sha256')!=parent['checkpoint_sha256']
            or pool.get('base_selection_sha256')!=frozen['base_selection']['sha256']):
        raise ValueError('R2 pool archive is not fully accepted')
    write(ROOT/'evidence/bfcl_v4_mt/thinking-r2-pool-status.json',pool)
    if pool['status']=='m2_predefined_skip':return {**result,'status':'M2_predefined_skip','pool_audit':pool}
    if pool['status']!='frozen':return {**result,'status':'R2_pool_not_admitted','pool_audit':pool}
    poolfile=str(Path(pool['pools']['wake_r2']['path']).parent/'pool-manifest.json');poolsha=pool['pool_manifest_sha256']
    pointer=LOCAL/'bfcl-main4-m2-prepare-job.json';prepared=receive(pointer,'training-plan-prepared.json')
    if prepared is None:
        if not pointer.exists():
            for slot in available():
                try:plan=dispatch(slot,'cross-modern-bfcl-main4-m2-prepare-'+poolsha[:12],'modern_prepare_bfcl_training.py',
                    ['--pool-manifest',poolfile,'--pool-sha256',poolsha,'--parent-manifest',parent_file],
                    spec={'phase':'fixed 32-slot M2 training specification'},timeout=1800)
                except SlotBusyError:continue
                write(pointer,{'plan':str(plan)});break
        return {**result,'status':'M2_specification_preparing','pool_audit':pool}
    job=prepared[0]['jobs']['m2'];pointer=LOCAL/'bfcl-main4-training-m2-job.json';trained=receive(pointer,'training-complete.json')
    if trained is None:
        if not pointer.exists():
            for slot in [s for s in available() if s in (6,8,9)]:
                identity='cross-modern-bfcl-main4-m2-'+poolsha[:12]
                try:plan=dispatch(slot,identity,'modern_train_benchmark.py',['--spec',job['spec']],
                    extra_env={'MODERN_TRAIN_ARCHIVE':json.dumps(capability(PREFIX+identity+'/training.tar.gz')),
                        'MODERN_TRAIN_REQUIRED_FREE_GIB':'110'},
                    spec={'phase':'fixed 32-slot M2, 2 epochs, 2 R2 wake + 2 R1 replay + 4 dorm'},timeout=86400)
                except SlotBusyError:continue
                write(pointer,{'plan':str(plan)});break
        return {**result,'status':'M2_training_running','expected_updates':job['expected_updates'],'pool_audit':pool}
    report=trained[0]
    if (report.get('group')!='m2' or report.get('updates')!=job['expected_updates']
            or report.get('pool_manifest_sha256')!=poolsha or report.get('archive',{}).get('full_oss_readback_verified') is not True
            or report.get('bitwise_rollback_verified') is not True or report.get('rollback_exception_elements')!={'keys':0,'values':0}
            or report.get('parent_checkpoint_sha256')!=parent['checkpoint_sha256']):
        raise ValueError('M2 final result does not match the admitted fixed schedule')
    return {**result,'status':'M2_complete_report_required','training':report,'pool_audit':pool}


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');args=p.parse_args()
    with (LOCAL/'bfcl-main4-r2.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/'bfcl-main4-r2-process.json',{'pid':os.getpid()})
        while True:
            state=tick();write(LOCAL/'bfcl-main4-r2-status.json',state)
            print(json.dumps({k:v for k,v in state.items() if k not in ('pool_audit','training')}),flush=True)
            if args.once or state['status'] in ('M2_predefined_skip','R2_pool_not_admitted','M2_complete_report_required'):return
            time.sleep(600)


if __name__=='__main__':main()
