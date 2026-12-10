"""Eight retained-slot collection shards, globally gated at most three seed passes."""
import argparse
import concurrent.futures
import fcntl
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,collect,mailboxes,oss_json,slot_ready,SlotBusyError
from modern_control import LOCAL,dispatch,capability


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def payload(plan,name):
    files=list((plan.parent/'retrieved/output').rglob(name))
    if len(files)!=1:raise ValueError('Missing or ambiguous R1 receipt: '+name)
    return json.loads(files[0].read_text())


def publish(kind,number,shard,slot,attempt=1):
    key=f'thinking-r1-{kind}-p{number}-s{shard}';identity=f'cross-modern-bfcl-{key}-v{attempt}'
    config=json.loads((LOCAL/'bfcl-thinking-r1-config.json').read_text())
    env={'MODERN_BFCL_THINKING_R1_CONFIG':json.dumps(config)}
    if kind=='collect':
        env['MODERN_COLLECTION_CHUNKS']=json.dumps([capability(f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/thinking-r1/{identity}/chunk-{i:03d}.tar.gz') for i in range(8)])
    elif kind=='audit':
        env['MODERN_POOL_ARCHIVE']=json.dumps(capability(f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/thinking-r1/{identity}/frozen-pools.tar.gz'))
    plan=dispatch(slot,identity,'modern_bfcl_thinking_r1.py',['--mode',kind,'--reflection-pass',str(number),'--shard',str(shard)],
        extra_env=env,spec={'phase':'approved fourteen-billion Thinking main-four R1 collection only','kind':kind,'reflection_pass':number,'shard':shard},
        timeout=86400 if kind=='collect' else 1800)
    write(LOCAL/(key+'-job.json'),{'plan':str(plan),'attempt':attempt,'slot':slot,'kind':kind,'number':number,'shard':shard})
    print(json.dumps({'published':key,'slot':slot,'attempt':attempt}),flush=True)


def receive(kind,number,shard):
    pointer=LOCAL/(f'thinking-r1-{kind}-p{number}-s{shard}-job.json')
    if not pointer.exists():return None
    item=json.loads(pointer.read_text());plan=Path(item['plan']);record=collect(plan)
    if record is None:return None
    if record['exit_code']:
        tail=(plan.parent/'retrieved/worker.log').read_text()[-6000:]
        recognized=('Input/output error' in tail or 'Archive full-readback SHA/size mismatch' in tail
            or record.get('error_type') in ('TimeoutError','HTTPError','URLError'))
        if recognized and item['attempt']<3:
            publish(kind,number,shard,item['slot'],item['attempt']+1);return None
        raise RuntimeError('R1 task failed; no automatic model-error retry: '+plan.parent.name+' '+tail[-1000:])
    name={'prepare':'thinking-r1-prepared.json','collect':'thinking-r1-complete.json','audit':'thinking-r1-audit.json'}[kind]
    report=payload(plan,name)
    if (report.get('passed') is not True or any(report.get(k)!=0 for k in ('test_tasks_read','dev_tasks_read','paid_API_requests'))):
        raise ValueError('R1 completion receipt violated the approved scope')
    if report.get('tasks',0) and kind=='collect' and not all(c['full_oss_readback_verified'] for c in report['chunks']):
        raise ValueError('Raw collection lacks full archive readback')
    return {'report':report,'receipt':{k:record[k] for k in ('archive_sha256','archive_size','exit_code','full_oss_readback_verified')},'plan':str(plan)}


def tick():
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        states=dict(executor.map(lambda pair:(pair[0],oss_json(pair[1]['status_object'])),mailboxes().items()))
    entries=[(p,json.loads(p.read_text())) for p in (RUN/'jobs').glob('slot*-*/plan.json')]
    available=[s for s in range(1,10) if slot_ready(s,states.get(f'slot{s:02d}'),entries)]
    result={'time':time.time(),'status':'running','reflection_pass':0,'expected_shards':8,'automatic_training_started':False,
        'dev_tasks_read':0,'test_tasks_read':0,'paid_API_requests':0,'retained_slots':len(states)}
    prepared=receive('prepare',0,0)
    if prepared is None:
        if not (LOCAL/'thinking-r1-prepare-p0-s0-job.json').exists() and available:publish('prepare',0,0,available.pop(0))
        result['stage']='preparing_immutable_protocol';return result
    config=json.loads((LOCAL/'bfcl-thinking-r1-config.json').read_text());expected={r['id'] for r in config['definition']['split']['roles']['train_r1']}
    previous=[]
    for number in range(3):
        result['reflection_pass']=number;parts=[receive('collect',number,shard) for shard in range(8)]
        rows=[r for part in parts if part for r in part['report']['rows']]
        if len({r['task_id'] for r in rows})!=len(rows) or not {r['task_id'] for r in rows}<=expected:raise ValueError('R1 shard overlap or unauthorized identities')
        result.update(stage='collecting',complete_shards=sum(part is not None for part in parts),tasks_in_completed_shards=len(rows),
            root_successes_in_completed_shards=sum(r['root_success'] for r in rows),strict_flips_in_completed_shards=sum(r['strict_flip'] for r in rows),
            wake_candidates_in_completed_shards=sum(r['wake_candidates'] for r in rows),previous_global_scans=previous)
        if not all(parts):
            for shard,part in enumerate(parts):
                if part is None and not (LOCAL/f'thinking-r1-collect-p{number}-s{shard}-job.json').exists() and available:
                    try:publish('collect',number,shard,available[0])
                    except SlotBusyError:available.pop(0);continue
                    available.pop(0)
            result['submitted_shards']=sum((LOCAL/f'thinking-r1-collect-p{number}-s{s}-job.json').exists() for s in range(8))
            return result
        if {r['task_id'] for r in rows}!=expected:raise ValueError('Global scan does not cover its exact still-failed cohort')
        audit=receive('audit',number,0)
        if audit is None:
            if not (LOCAL/f'thinking-r1-audit-p{number}-s0-job.json').exists() and available:publish('audit',number,0,available.pop(0))
            result['stage']='global_pool_audit';return result
        summary=audit['report'];previous.append(summary);result['pool_audit']=summary
        write(ROOT/'evidence/bfcl_v4_mt/thinking-r1-pool-status.json',summary)
        if summary['status'] in ('frozen','three_passes_exhausted_target_unmet'):
            result.update(status=summary['status'],stage='report_required_no_automatic_training',pool_audit_receipt=audit['receipt']);return result
        if summary['status']!='additional_seed_pass_required':raise ValueError('Unexpected global pool status')
        successful={r['task_id'] for r in rows if r['root_success'] or r['strict_flip']};expected-=successful
    raise ValueError('Unreachable pass count')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');parser.add_argument('--interval',type=int,default=600);args=parser.parse_args()
    with (LOCAL/'thinking-r1-coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/'thinking-r1-coordinator-pid.json',{'pid':os.getpid(),'scope':'approved main-four 14B Thinking train_r1 only'})
        while True:
            try:result=tick()
            except Exception as exc:
                print(json.dumps({'coordinator_error':type(exc).__name__,'message':str(exc)[:1600]}),flush=True)
                if args.once:raise
                time.sleep(min(args.interval,60));continue
            write(LOCAL/'thinking-r1-progress.json',result);write(ROOT/'evidence/bfcl_v4_mt/thinking-r1-progress.json',result)
            print(json.dumps(result),flush=True)
            if args.once or result['status']!='running':return
            time.sleep(min(args.interval,30) if result['stage'] in ('preparing_immutable_protocol','global_pool_audit') else args.interval)


if __name__=='__main__':main()
