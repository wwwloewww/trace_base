"""Evaluate the fixed final registry on dev only, using retained H20 mailboxes."""
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from modern_control import LOCAL,dispatch,capability
from run_modern_bfcl_thinking_r1 import write
from run_modern_bfcl_thinking_r2 import receive,available,SlotBusyError
from cross_model_control import collect

SHARDS=8
PREFIX='visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/main4-dev/'


def validate_reports(reports,*,group,artifact_sha,final_sha,split_sha,task_ids):
    seen=[]
    for shard,report in enumerate(reports):
        if report is None:continue
        expected=task_ids[shard::SHARDS]
        if (report.get('passed') is not True or report.get('group')!=group or report.get('role')!='dev'
                or report.get('shard')!=shard or report.get('shards')!=SHARDS
                or report.get('artifact_sha256')!=artifact_sha or report.get('final_manifest_sha256')!=final_sha
                or report.get('split_sha256')!=split_sha or report.get('paid_API_requests')!=0
                or not report.get('chunks') or not all(c.get('full_oss_readback_verified') is True for c in report['chunks'])
                or report.get('tasks')!=len(expected) or [r['task_id']for r in report['rows']]!=expected):
            raise ValueError('Dev receipt differs from its fixed group, shard, role, or verified archive')
        seen+=report['rows']
    if len({r['task_id']for r in seen})!=len(seen):raise ValueError('Duplicate dev tasks')
    return seen


def tick():
    frozen=receive(LOCAL/'bfcl-main4-final-freeze-job.json','final-groups-frozen.json')
    if frozen is None:return {'status':'waiting_for_final_registry','test_tasks_read':0}
    final=frozen[0];registry=final['registry'];final_sha=final['final_manifest_sha256']
    if final.get('passed') is not True or final.get('test_released') is not False:
        raise PermissionError('Dev requires a frozen registry without a test release')
    split=ROOT/'manifests/bfcl_v4_main4_split.json'
    if hashlib.sha256(split.read_bytes()).hexdigest()!=registry['split_sha256']:raise ValueError('Dev split identity changed')
    tasks=[r['id']for r in json.loads(split.read_text())['roles']['dev']]
    if len(tasks)!=120 or len(set(tasks))!=120:raise ValueError('Expected exactly 120 isolated dev identities')
    spec=json.loads((LOCAL/'bfcl-main4-final-freeze-spec.json').read_text());gate=spec['base_selection']
    if gate['sha256']!=registry['base_selection_sha256']:raise ValueError('Dev base selection changed')
    pending=[];summary={};completed=0;running=0;failed={}
    for group,artifact in registry['groups'].items():
        group_id=hashlib.sha256((group+':'+artifact['sha256']).encode()).hexdigest()
        reports=[]
        for shard in range(SHARDS):
            pointer=LOCAL/f'bfcl-main4-dev-{group_id[:16]}-s{shard}-job.json'
            receipt=collect(Path(json.loads(pointer.read_text())['plan']))if pointer.exists()else None
            if receipt and receipt['exit_code']!=0:
                if receipt.get('full_oss_readback_verified') is not True:raise ValueError('Unverified failed dev receipt')
                failed[f'{group}:s{shard}']=receipt;reports.append(None);continue
            result=receive(pointer,'eval-complete.json')
            reports.append(result[0]if result else None)
            if result:completed+=1
            elif pointer.exists():running+=1
            else:pending.append((group,group_id,shard,pointer))
        rows=validate_reports(reports,group=group,artifact_sha=artifact['sha256'],final_sha=final_sha,
            split_sha=registry['split_sha256'],task_ids=tasks)
        directory=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/results/bfcl_final')/final_sha/'dev'/group_id/'summaries'
        summary[group]={'tasks_verified':len(rows),'successes_verified':sum(r['success']for r in rows),
            'completed_shards':sum(r is not None for r in reports),'artifact_sha256':artifact['sha256'],
            'summaries':[str(directory/f'shard{s:02d}-of-{SHARDS:02d}.json')for s in range(SHARDS)]}
    slots=available()if pending else []
    for group,group_id,shard,pointer in pending:
        if not slots:break
        slot=slots.pop(0);identity=f'cross-modern-bfcl-main4-dev-{final_sha[:8]}-{group_id[:12]}-s{shard}'
        try:plan=dispatch(slot,identity,'modern_eval_bfcl_final.py',['--group',group,'--role','dev',
            '--shard',str(shard),'--shards',str(SHARDS),'--base-selection',gate['path'],'--final-sha256',final_sha],
            extra_env={'MODERN_COLLECTION_CHUNKS':json.dumps([capability(PREFIX+identity+f'/chunk-{i:03d}.tar.gz')for i in range(3)]),
                'MODERN_REQUIRED_INFERENCE_FREE_GIB':'64'},
            spec={'phase':'fixed final registry dev engineering acceptance only','group':group,
                'final_manifest_sha256':final_sha,'test_release_requested':False},timeout=86400)
        except SlotBusyError:continue
        write(pointer,{'plan':str(plan)});running+=1
    total=len(registry['groups'])*SHARDS
    stage='dev_complete_report_required'if completed==total else'dev_incomplete_report_required'if completed+len(failed)==total else'dev_running'
    state={'status':stage,
        'time':time.time(),'final_manifest_sha256':final_sha,'groups':summary,'completed_shards':completed,
        'running_shards':running,'failed_shards':failed,'expected_shards':total,
        'dev_tasks_verified':sum(r['tasks_verified']for r in summary.values()),'expected_dev_tasks':len(registry['groups'])*120,
        'checkpoint_or_hyperparameter_selection':False,'test_tasks_read':0,'test_release_requested':False,'paid_API_requests':0}
    write(ROOT/'evidence/bfcl_v4_mt/thinking-dev-progress.json',state)
    return state


def main():
    with (LOCAL/'bfcl-main4-dev.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/'bfcl-main4-dev-process.json',{'pid':os.getpid()})
        while True:
            state=tick();write(LOCAL/'bfcl-main4-dev-status.json',state)
            print(json.dumps({k:v for k,v in state.items()if k!='groups'}),flush=True)
            if state['status'] in ('dev_complete_report_required','dev_incomplete_report_required'):return
            time.sleep(600)


if __name__=='__main__':main()
