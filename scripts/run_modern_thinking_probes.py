"""Finite approved probe queue; never launches R1 training or opens dev/test."""
import argparse,concurrent.futures,fcntl,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,collect,mailboxes,oss_json,slot_ready,SlotBusyError
from modern_control import LOCAL,REMOTE,dispatch,capability


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def jobs():
    return ([{'key':f'bfcl-thinking-{size}-shard{shard}','benchmark':'bfcl','size':size.upper(),'shard':shard}
        for shard in range(3) for size in ('8b','14b')]+
        [{'key':f'dp-{size}-{mode}-reflect10','benchmark':'dp','size':size.upper(),'mode':mode}
         for size,mode in [('8b','no-think'),('14b','no-think'),('8b','think'),('14b','think')]])


def payload(plan,name):
    found=list((plan.parent/'retrieved/output').rglob(name))
    if len(found)!=1:raise ValueError('Missing or duplicated completed probe receipt: '+name)
    return json.loads(found[0].read_text())


def launch(item,slot,attempt=1):
    identity='cross-modern-'+('bfcl-main4-think-'+item['size'].lower()+f"-shard{item['shard']}" if item['benchmark']=='bfcl'
        else f"dp-{item['size'].lower()}-{item['mode']}-reflect10")+f'-v{attempt}'
    if item['benchmark']=='bfcl':
        definition=json.loads((LOCAL/'bfcl-thinking-probe-definition.json').read_text())
        chunks=[capability(f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/thinking-probes/{identity}/chunk-{i:03d}.tar.gz') for i in range(3)]
        script='modern_bfcl_thinking_probe.py';args=['--model-size',item['size'],'--shard',str(item['shard']),'--shards','3']
        env={'MODERN_BFCL_THINKING_PROBE':json.dumps(definition),'MODERN_COLLECTION_CHUNKS':json.dumps(chunks)}
    else:
        chunks=[capability(f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/thinking-probes/{identity}/chunk-{i:03d}.tar.gz') for i in range(8)]
        script='modern_planning_step0.py';args=['--data-root',REMOTE+'/data/deepplanning-scene-v1','--split-decision',REMOTE+'/data/deepplanning-scene-v1/split-decision.json',
            '--phase','sweetspot','--model-size',item['size'],'--reflection-probe']
        if item['mode']=='think':args+=['--thinking']
        env={'MODERN_PLANNING_CHUNKS':json.dumps(chunks)}
    plan=dispatch(slot,identity,script,args,extra_env=env,spec={'phase':'finite approved Thinking and four-mode probes',**item},timeout=21600)
    write(LOCAL/(item['key']+'-job.json'),{'plan':str(plan),'attempt':attempt})
    print(json.dumps({'dispatched':item['key'],'slot':slot,'attempt':attempt}),flush=True)


def tick():
    def read(pair):return pair[0],oss_json(pair[1]['status_object'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:states=dict(executor.map(read,mailboxes().items()))
    prior=LOCAL/'thinking-probes-progress.json';state=json.loads(prior.read_text()) if prior.exists() else {}
    observations=state.get('observations',{})
    for name,status in states.items():
        if not status:continue
        identity=status.get('command_id','')
        for line in status.get('worker_log_tail','').splitlines():
            if not line.startswith('{'):continue
            try:row=json.loads(line)
            except ValueError:continue
            if 'task_id' in row and identity.startswith('cross-modern-') and ('bfcl-main4-think' in identity or '-reflect10-' in identity):
                observations.setdefault(identity,{})[row['task_id']]=row
    reports={};pending=[];errors={}
    for item in jobs():
        pointer=LOCAL/(item['key']+'-job.json')
        if not pointer.exists():pending.append(item);continue
        pointer_data=json.loads(pointer.read_text());plan=Path(pointer_data['plan']);record=collect(plan)
        if record is None:continue
        if record['exit_code']!=0:
            log=(plan.parent/'retrieved/worker.log').read_text()[-6000:]
            recognized=('Input/output error' in log and ('materialize' in log or 'pending.replace' in log)
                or 'Archive full-readback SHA/size mismatch' in log or record.get('error_type') in ('TimeoutError','HTTPError','URLError'))
            attempt=pointer_data.get('attempt',2 if '-v2' in plan.parent.name else 1)
            if recognized and attempt<3:
                slot=json.loads(plan.read_text())['slot'];launch(item,slot,attempt+1)
            else:errors[item['key']]={'exit_code':record['exit_code'],'log_tail':log[-1200:]}
            continue
        name='thinking-probe-complete.json' if item['benchmark']=='bfcl' else 'planning-step0-complete.json'
        report=payload(plan,name)
        if not report.get('passed'):raise ValueError('A completed probe did not pass its implementation gate')
        reports[item['key']]={'receipt':record,'report':report}
    entries=[(p,json.loads(p.read_text())) for p in (RUN/'jobs').glob('slot*-*/plan.json')]
    available=[slot for slot in range(1,10) if slot_ready(slot,states.get(f'slot{slot:02d}'),entries)]
    # Prefer already prepared planning workers; bootstrap-only workers remain
    # unregistered until their project runtime has actually been verified.
    for slot in available:
        candidate=next((x for x in pending if x['benchmark']=='dp' and slot in (1,3,4)),None)
        if candidate is None:candidate=next((x for x in pending if x['benchmark']=='bfcl'),None)
        if candidate is None:continue
        try:launch(candidate,slot)
        except SlotBusyError:continue
        pending.remove(candidate)
    bfcl={};planning={}
    for size in ('8B','14B'):
        finished=[v['report'] for k,v in reports.items() if k.startswith('bfcl-thinking-'+size.lower())]
        rows=[r for part in finished for r in part['rows']]
        if len({r['task_id'] for r in rows})!=len(rows):raise ValueError('Duplicate BFCL probe task')
        bfcl[size]={'complete_shards':len(finished),'tasks_completed_in_finished_shards':len(rows),'expected_tasks':40,
            'root_successes':sum(r['root_success'] for r in rows),'strict_flips':sum(r['strict_flip'] for r in rows)}
        if len(finished)==3:
            expected={x['id'] for x in json.loads((LOCAL/'bfcl-thinking-probe-definition.json').read_text())['cohort']['tasks']}
            if {r['task_id'] for r in rows}!=expected:raise ValueError('Probe differs from fixed forty-task cohort')
            failures=sum(not r['root_success'] for r in rows);flips=sum(r['strict_flip'] for r in rows)
            categories={cat:{'tasks':sum(r['category']==cat for r in rows),'root_successes':sum(r['root_success'] for r in rows if r['category']==cat),
                'strict_flips':sum(r['strict_flip'] for r in rows if r['category']==cat)} for cat in sorted({r['category'] for r in rows})}
            bfcl[size].update(root_success_rate=bfcl[size]['root_successes']/40,strict_flip_per_failed_root=flips/failures if failures else None,
                strict_flip_per_all_tasks=flips/40,categories=categories,carrier_checks=[x['carrier_check'] for x in finished],
                wake_candidates=sum(r['wake_candidates'] for r in rows),dorm_candidates=sum(r['dorm_candidates'] for r in rows))
    for key,value in reports.items():
        if key.startswith('dp-'):
            r=value['report'];planning[key]={k:r[k] for k in ('tasks','successes','success_rate','tool_parse_rate','reflection_probe')}
    result={'time':time.time(),'status':'completed_report_required' if len(reports)==10 else 'probe_error' if errors else 'running',
        'complete_jobs':len(reports),'expected_jobs':10,'pending_not_submitted':[x['key'] for x in pending],
        'errors':errors,'bfcl':bfcl,'planning':planning,'observations':observations,
        'paid_API_requests':0,'dev_tasks_read':0,'test_tasks_read':0,'full_R1_or_training_automatically_started':False}
    write(prior,result)
    write(ROOT/'evidence/modern_benchmarks/thinking-probes-progress.json',{k:v for k,v in result.items() if k not in ('observations','errors')})
    print(json.dumps({k:result[k] for k in ('status','complete_jobs','pending_not_submitted','errors')}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--interval',type=int,default=600);a=p.parse_args()
    lock=(LOCAL/'thinking-probes-coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(LOCAL/'thinking-probes-coordinator-pid.json',{'pid':os.getpid(),'scope':'only ten approved probes'})
    while True:
        try:result=tick()
        except Exception as exc:
            print(json.dumps({'coordinator_error':type(exc).__name__,'message':str(exc)[:400]}),flush=True)
            if a.once:raise
            time.sleep(min(a.interval,60));continue
        if a.once or result['status']=='completed_report_required':return
        time.sleep(a.interval)

if __name__=='__main__':main()
