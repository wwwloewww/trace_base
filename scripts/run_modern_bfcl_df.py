"""A-only queue: three existing training jobs, frozen finals, original dev, stop."""
import fcntl,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from modern_control import LOCAL,REMOTE,dispatch,capability
from cross_model_control import collect,SlotBusyError
from run_modern_bfcl_thinking_r1 import write
from run_modern_bfcl_thinking_r2 import receive,available

GROUPS={'unanchored-kv':'DF-Unanchored KV','m1':'DF-Dormant KV M1','dormant-lora':'DF-Dormant LoRA'}
PREFIX='visual-intelligence/PROJECT_OWNER/trace-base/bfcl-thinking-action-focused-v1/'


def tick():
    state={'time':time.time(),'test_tasks_read':0,'test_release_requested':False,'paid_API_requests':0}
    parts={k:receive(LOCAL/f'bfcl-df-v1-training-{k}-job.json','training-complete.json')for k in GROUPS if k!='m1'}
    merged=LOCAL/'bfcl-df-world4-merged-training-job.json'
    m1=LOCAL/'bfcl-df-v1-training-m1-job.json'
    full=LOCAL/'bfcl-df-world4-finalize-job.json'
    full_is_canonical=full.exists() and json.loads(m1.read_text())['plan']==json.loads(full.read_text())['plan']
    if merged.exists() and not full_is_canonical:
        m1=merged
    parts['m1']=receive(m1,'training-complete.json')
    if not all(parts.values()):return {**state,'status':'training_running','completed_groups':[k for k,v in parts.items()if v]}
    train={k:v[0]for k,v in parts.items()}
    for k,r in train.items():
        if (r['updates']!=46 or r.get('experiment_variant')!='decision_focused_wake_v1'
                or r['archive'].get('full_oss_readback_verified')is not True):raise ValueError('Unaccepted DF training')
    write(ROOT/'evidence/bfcl_v4_mt/df-v1-training-final.json',train)
    pointer=LOCAL/'bfcl-df-v1-final-freeze-job.json';frozen=receive(pointer,'df-final-groups-frozen.json')
    if frozen is None:
        if not pointer.exists():
            slots=[s for s in available()if s in (1,4,5,9)]
            if slots:
                config=json.loads(m1.read_text())['spec']
                plan=dispatch(slots[0],'cross-modern-bfcl-df-v1-freeze','modern_freeze_bfcl_df.py',[],
                    extra_env={'MODERN_DF_FINAL_SPEC':json.dumps({'base_selection':config['base_selection'],'training':train})},
                    spec={'phase':'A: freeze three DF final checkpoints; dev only'},timeout=1800);write(pointer,{'plan':str(plan)})
        return {**state,'status':'final_registry_preparing'}
    final=frozen[0];write(ROOT/'evidence/bfcl_v4_mt/df-v1-final-groups.json',{'final':final,'control_receipt':frozen[1]})
    registry=final['registry'];final_sha=final['final_manifest_sha256'];manifest=json.loads((ROOT/'manifests/bfcl_v4_main4_split.json').read_text())
    expected=[r['id']for r in manifest['roles']['dev']];summary={};pending=[];completed=0
    for group,artifact in registry['groups'].items():
        gid=hashlib.sha256((group+':'+artifact['sha256']).encode()).hexdigest();rows=[]
        for shard in range(8):
            pointer=LOCAL/f'bfcl-df-v1-dev-{gid[:16]}-s{shard}-job.json';result=receive(pointer,'eval-complete.json')
            if result:
                report=result[0]
                if (report['role']!='dev'or report['group']!=group or report['artifact_sha256']!=artifact['sha256']
                        or report['final_manifest_sha256']!=final_sha or [r['task_id']for r in report['rows']]!=expected[shard::8]
                        or not all(c['full_oss_readback_verified']for c in report['chunks'])):raise ValueError('DF dev scope changed')
                rows+=report['rows'];completed+=1
            elif not pointer.exists():pending.append((group,gid,shard,pointer))
        summary[group]={'tasks_verified':len(rows),'successes_verified':sum(r['success']for r in rows),'artifact_sha256':artifact['sha256']}
    # The resident mailbox protects each in-flight τ² task. Once a card
    # returns its verified τ² receipt, use it for the unchanged dev shards.
    slots=available() if pending else []
    dispatched=0
    for group,gid,shard,pointer in pending:
        if not slots:break
        slot=slots.pop(0);identity=f'cross-modern-bfcl-df-v1-dev-{gid[:12]}-s{shard}'
        try:plan=dispatch(slot,identity,'modern_eval_bfcl_final.py',['--group',group,'--role','dev','--shard',str(shard),'--shards','8',
            '--base-selection',final['base_selection']['path'],'--final-sha256',final_sha,'--decision-focused-registry',REMOTE+'/bfcl-thinking-action-focused-v1/final-groups.json'],
            extra_env={'MODERN_COLLECTION_CHUNKS':json.dumps([capability(PREFIX+identity+f'/chunk-{i:03d}.tar.gz')for i in range(3)]),
                'MODERN_REQUIRED_INFERENCE_FREE_GIB':'64'},spec={'phase':'A: fixed DF final dev, no R2 or test'},timeout=86400)
        except SlotBusyError:continue
        write(pointer,{'plan':str(plan)})
        dispatched+=1
    return {**state,'status':'dev_complete_report_and_pause_required'if completed==24 else'dev_running',
        'final_manifest_sha256':final_sha,'groups':summary,'completed_shards':completed,'expected_shards':24,
        'dev_tasks_verified':sum(v['tasks_verified']for v in summary.values()),'expected_dev_tasks':360,
        'dev_shards_waiting_for_slot':len(pending)-dispatched}


def main():
    with (LOCAL/'bfcl-df-v1.lock').open('a')as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        write(LOCAL/'bfcl-df-v1-process.json',{'pid':os.getpid()})
        while True:
            r=tick();write(LOCAL/'bfcl-df-v1-status.json',r);write(ROOT/'evidence/bfcl_v4_mt/df-v1-progress.json',r)
            print(json.dumps({k:v for k,v in r.items()if k!='groups'}),flush=True)
            if r['status']=='dev_complete_report_and_pause_required':return
            if r['status']=='final_registry_preparing' or (
                    r['status']=='training_running' and (LOCAL/'bfcl-df-world4-merged-training-job.json').exists()):
                time.sleep(30)
            else:
                time.sleep(90 if r.get('dev_shards_waiting_for_slot') else 600)


if __name__=='__main__':main()
