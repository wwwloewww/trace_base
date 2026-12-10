"""Read-only R2 progress from OSS; never confuse a log-tail count with frozen data."""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import collect,oss_json,mailboxes
from run_modern_bfcl_thinking_r1 import payload,write


def snapshot():
    local=ROOT/'runs/modern_benchmarks';state=json.loads((local/'bfcl-main4-r2-status.json').read_text())
    parent=state['parent_checkpoint_sha256'];config=json.loads((local/'bfcl-thinking-r1-config.json').read_text())
    cohort=[r['id']for r in config['definition']['split']['roles']['train_r2']]
    if len(cohort)!=160 or len(set(cohort))!=160:raise ValueError('Frozen R2 identities changed')
    private=local/'main4-r2-live-observations.json'
    saved=json.loads(private.read_text())if private.exists()else {'parent_checkpoint_sha256':parent,'rows':{}}
    if saved['parent_checkpoint_sha256']!=parent:raise ValueError('Cannot mix different M1 parents')
    observations=saved['rows'];parts=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8)as executor:
        states=dict(executor.map(lambda kv:(kv[0],oss_json(kv[1]['status_object'])),mailboxes().items()))
    for shard in range(8):
        selected=cohort[shard::8];pointer=local/f'bfcl-main4-r2-collect-s{shard}-job.json'
        if not pointer.exists():
            parts.append({'shard':shard,'stage':'not_submitted','reported_cases':0,'expected_cases':len(selected)});continue
        file=Path(json.loads(pointer.read_text())['plan']);plan=json.loads(file.read_text());s=states.get(f"slot{plan['slot']:02d}")or{}
        receipt=collect(file)if s.get('stage')=='idle'or(file.parent/'retrieval.json').exists()else None
        rows=[]
        if receipt and receipt['exit_code']==0:
            report=payload(file,'collection-complete.json')
            if (receipt.get('full_oss_readback_verified')is not True or report['source_role']!='train_r2'
                    or report['parent_artifact_sha256']!=parent or not all(c['full_oss_readback_verified']for c in report['chunks'])):
                raise ValueError('R2 completion or source archive provenance changed')
            rows=report['rows']
            if len(rows)!=len(selected)or {r['task_id']for r in rows}!=set(selected):raise ValueError('R2 shard coverage changed')
        elif s.get('command_id')==plan['id']:
            for line in s.get('worker_log_tail','').splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if 'task_id'in r and 'parent_artifact_sha256'in r:rows.append(r)
        for row in rows:
            if (row['task_id']not in selected or row['source_split']!='train_r2' or row['reflection_pass']!=0
                    or row['parent_artifact_sha256']!=parent or row['model_revision']!=config['protocol']['model_revision']):
                raise ValueError('R2 observation belongs to another task, role, seed or model')
            key=f"{shard}:{row['task_id']}"
            if key in observations and observations[key]!=row:raise ValueError('Observed completed outcome changed')
            observations[key]=row
        known=[r for key,r in observations.items()if key.startswith(f'{shard}:')]
        indexes=[selected.index(r['task_id'])for r in known]
        stage=('complete'if receipt['exit_code']==0 else'failed')if receipt else s.get('stage','unavailable')if s.get('command_id')==plan['id']else'awaiting_receipt'
        parts.append({'shard':shard,'slot':plan['slot'],'stage':stage,'reported_cases':max(indexes)+1 if indexes else 0,
            'outcomes_observed':len(known),'expected_cases':len(selected),'finished_exit_code':receipt['exit_code']if receipt else None,
            'heartbeat_age_seconds':round(time.time()-s['time'])if s.get('time')else None,
            'verified_finished_shard':bool(receipt and receipt['exit_code']==0 and receipt['full_oss_readback_verified'])})
    write(private,{'parent_checkpoint_sha256':parent,'rows':observations});private.chmod(0o600)
    rows=list(observations.values())
    result={'status':'collection_complete'if all(p.get('verified_finished_shard')for p in parts)else'collection_running',
        'time':time.time(),'kind':'live_observed_outcomes_not_final_frozen_pool','source_role':'train_r2','tasks':160,
        'parent_checkpoint_sha256':parent,'shards':parts,'reported_cases':sum(p['reported_cases']for p in parts),
        'outcomes_observed':len(rows),'root_successes_observed':sum(r['root_success']for r in rows),
        'strict_flipped_tasks_observed':sum(r['strict_flip']for r in rows),
        'wake_candidates_observed':sum(r['wake_candidates']for r in rows),'dorm_candidates_observed':sum(r['dorm_candidates']for r in rows),
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'new_rollouts':0}
    write(ROOT/'evidence/bfcl_v4_mt/thinking-r2-live.json',result);return result


if __name__=='__main__':print(json.dumps(snapshot(),ensure_ascii=False))
