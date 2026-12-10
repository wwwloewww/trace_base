"""Read-only live counts; preserve observed outcomes when bounded log tails rotate."""
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import collect,mailboxes,oss_json


def snapshot():
    local=ROOT/'runs/modern_benchmarks';config=json.loads((local/'bfcl-thinking-r1-config.json').read_text())
    cohort=config['definition']['split']['roles']['train_r1']
    protocol_sha=hashlib.sha256((json.dumps(config['protocol'],sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()).hexdigest()
    pointers=list(local.glob('thinking-r1-collect-p*-s*-job.json'))
    number=max(int(p.name.split('-p')[1].split('-')[0]) for p in pointers)
    expected={r['id']for r in cohort};prior_observations={}
    for prior in range(number):
        rows=[]
        for shard in range(8):
            p=local/f'thinking-r1-collect-p{prior}-s{shard}-job.json';plan=Path(json.loads(p.read_text())['plan'])
            receipt=json.loads((plan.parent/'retrieval.json').read_text())
            if receipt['exit_code']!=0 or receipt['full_oss_readback_verified']is not True:raise ValueError('Previous pass is not fully verified')
            part=json.loads((plan.parent/'retrieved/output/thinking-r1-complete.json').read_text())['rows'];rows+=part
            for row in part:
                if row['protocol_sha256']!=protocol_sha or row['reflection_pass']!=prior:raise ValueError('Previous scan protocol changed')
                prior_observations[f"{prior}:{shard}:{row['task_id']}"]=row
        if len(rows)!=len(expected)or {r['task_id']for r in rows}!=expected:raise ValueError('Previous scan coverage changed')
        expected-={r['task_id']for r in rows if r['root_success']or r['strict_flip']}
    ordered=[r['id']for r in cohort if r['id']in expected]
    private=local/'thinking-r1-live-observations.json';observations=json.loads(private.read_text())if private.exists()else{}
    for key,row in prior_observations.items():
        if key in observations and observations[key]!=row:raise ValueError('Verified historical outcome changed')
        observations[key]=row
    with concurrent.futures.ThreadPoolExecutor(max_workers=8)as executor:
        states=dict(executor.map(lambda kv:(kv[0],oss_json(kv[1]['status_object'])),mailboxes().items()))
    parts=[]
    for shard in range(8):
        pointer=local/f'thinking-r1-collect-p{number}-s{shard}-job.json';selected=ordered[shard::8]
        if not pointer.exists():
            parts.append({'shard':shard,'stage':'not_yet_submitted','reported_cases':0,'expected_cases':len(selected)});continue
        planfile=Path(json.loads(pointer.read_text())['plan']);plan=json.loads(planfile.read_text());state=states.get(f"slot{plan['slot']:02d}")or{}
        rows=[];receipt=collect(planfile)if state.get('stage')=='idle' or (planfile.parent/'retrieval.json').exists()else None
        if receipt and receipt['exit_code']==0:
            rows=json.loads((planfile.parent/'retrieved/output/thinking-r1-complete.json').read_text())['rows']
        elif state.get('command_id')==plan['id']:
            for line in state.get('worker_log_tail','').splitlines():
                try:row=json.loads(line)
                except ValueError:continue
                if 'task_id'in row and 'protocol_sha256'in row:rows.append(row)
        for row in rows:
            if (row['task_id']not in selected or row['reflection_pass']!=number or row['protocol_sha256']!=protocol_sha
                    or row['source_split']!='train_r1' or row['model_revision']!=config['protocol']['model_revision']):
                raise ValueError('Live outcome belongs to a different role, shard or protocol')
            key=f"{number}:{shard}:{row['task_id']}"
            if key in observations and observations[key]!=row:raise ValueError('A completed observed outcome changed')
            observations[key]=row
        known=[r for key,r in observations.items()if key.startswith(f'{number}:{shard}:')]
        indices=[selected.index(r['task_id'])for r in known]
        stage=('complete'if receipt['exit_code']==0 else'failed')if receipt else state.get('stage','observation_unavailable')if state.get('command_id')==plan['id']else'awaiting_receipt'
        parts.append({'shard':shard,'slot':plan['slot'],'stage':stage,'slot_stage':state.get('stage','observation_unavailable'),
            'finished_exit_code':receipt['exit_code']if receipt else None,
            'heartbeat_age_seconds':round(time.time()-state['time'])if state.get('time')else None,
            'reported_cases':max(indices)+1 if indices else 0,'expected_cases':len(selected),'outcomes_observed':len(known),
            'verified_finished_shard':bool(receipt and receipt['exit_code']==0 and receipt['full_oss_readback_verified']),
            'traceback_in_current_log_tail':'Traceback (most recent call last)'in state.get('worker_log_tail','')})
    pending=private.with_suffix('.writing');pending.write_text(json.dumps(observations,ensure_ascii=False)+'\n');pending.chmod(0o600);pending.replace(private)
    rows=list(observations.values())
    result={'time':time.time(),'kind':'live_observed_outcomes_not_final_frozen_pool','reflection_pass':number,'shards':parts,
        'current_pass_reported_cases':sum(r['reported_cases']for r in parts),'current_pass_expected_cases':len(ordered),
        'outcomes_observed_across_passes':len(rows),'unique_tasks_observed':len({r['task_id']for r in rows}),
        'strict_flipped_tasks_observed':len({r['task_id']for r in rows if r['strict_flip']}),
        'wake_candidates_from_observed_outcomes':sum(r['wake_candidates']for r in rows),
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'new_rollouts':0}
    path=ROOT/'evidence/bfcl_v4_mt/thinking-r1-live.json';pending=path.with_suffix('.writing');pending.write_text(json.dumps(result,indent=2)+'\n');pending.replace(path)
    return result


if __name__=='__main__':
    result=snapshot();print(json.dumps(result,ensure_ascii=False))
