"""Read verified dev OSS archives one at a time into RAM; save counts only."""
import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path,PurePosixPath

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from dormant_kv.benchmark_dev_metrics import CATEGORIES,DEFINITIONS,episode_counts,summarize
from run_modern_bfcl_thinking_r1 import write
from modern_control import LOCAL


def oss_archive(chunk):
    if not chunk.get('full_oss_readback_verified')or not chunk['object_key'].startswith((
        'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/main4-dev/',
        'visual-intelligence/PROJECT_USER/trace-base/bfcl-thinking-action-focused-v1/cross-modern-bfcl-df-v1-dev-')):
        raise PermissionError('Only verified dev archives may be analyzed')
    env={k:v for k,v in os.environ.items()if k.lower()not in ('http_proxy','https_proxy','all_proxy')}
    for attempt in range(3):
        try:
            data=subprocess.run(['/usr/local/bin/ossutil','cat','oss://PROJECT_BUCKET/'+chunk['object_key']],
                check=True,capture_output=True,env=env,timeout=180).stdout;break
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==2:raise
            time.sleep(2)
    contents,footer=data[:chunk['bytes']],data[chunk['bytes']:]
    if footer and not re.fullmatch(rb'\s*[0-9]+(?:\.[0-9]+)?\(s\) elapsed\s*',footer):raise ValueError('Unexpected OSS CLI framing')
    if len(contents)!=chunk['bytes']or hashlib.sha256(contents).hexdigest()!=chunk['sha256']:
        raise ValueError('Dev raw archive SHA/size mismatch')
    return contents


def shard_metrics(report,receipt,definition_sha):
    expected={row['task_id']:row for row in report['rows']};seen={};archive_hashes=[]
    for chunk in report['chunks']:
        data=oss_archive(chunk);archive_hashes.append(chunk['sha256'])
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz')as archive:
            for member in archive:
                if member.isdir():continue
                task_id=PurePosixPath(member.name).name.removesuffix('.json')
                if not member.isfile()or task_id not in expected or task_id in seen:raise ValueError('Unexpected or duplicate dev archive member')
                body=archive.extractfile(member).read();row=expected[task_id]
                if hashlib.sha256(body).hexdigest()!=row['trajectory_sha256']:raise ValueError('Dev trajectory changed after evaluation')
                episode=json.loads(body)
                if (episode.get('task_id')!=task_id or episode.get('group')!=report['group']or episode.get('role')!='dev'
                        or episode.get('artifact_sha256')!=report['artifact_sha256']
                        or episode.get('final_manifest_sha256')!=report['final_manifest_sha256']
                        or episode.get('split_sha256')!=report['split_sha256']or episode['success']!=row['success']):
                    raise ValueError('Trajectory is outside the frozen dev group or role')
                counts=episode_counts(episode)
                if counts['executor_accepted_tool_calls']!=row['legal_tool_calls']:raise ValueError('Executor counts changed')
                seen[task_id]={'task_id':task_id,'category':row['category'],'trajectory_sha256':row['trajectory_sha256'],'counts':counts}
    if set(seen)!=set(expected):raise ValueError('Incomplete raw dev archive coverage')
    return {'group':report['group'],'shard':report['shard'],'rows':[seen[r['task_id']]for r in report['rows']],
        'source_control_archive_sha256':receipt['archive_sha256'],'raw_archive_sha256':archive_hashes,
        'metric_definition_sha256':definition_sha,'raw_archives_full_oss_readback_verified':True}


def analyze(only_group=None,*,decision_focused=False):
    frozen=json.loads((ROOT/'evidence/bfcl_v4_mt'/('df-v1-final-groups.json'if decision_focused else'thinking-final-groups.json')).read_text())['final']
    final_sha=frozen['final_manifest_sha256'];registry=frozen['registry']
    splitfile=ROOT/'manifests/bfcl_v4_main4_split.json'
    if hashlib.sha256(splitfile.read_bytes()).hexdigest()!=registry['split_sha256']:raise ValueError('Dev split identity changed')
    tasks=json.loads(splitfile.read_text())['roles']['dev'];task_ids=[r['id']for r in tasks];categories={r['id']:r['category']for r in tasks}
    definition_sha=hashlib.sha256((ROOT/'src/dormant_kv/benchmark_dev_metrics.py').read_bytes()).hexdigest()
    groups={};all_receipts={};cache=LOCAL/'dev-metrics-cache'/final_sha/definition_sha
    for group,artifact in registry['groups'].items():
        if only_group and group!=only_group:continue
        group_id=hashlib.sha256((group+':'+artifact['sha256']).encode()).hexdigest();rows=[];proofs=[]
        for shard in range(8):
            pointer=LOCAL/f'{"bfcl-df-v1"if decision_focused else"bfcl-main4"}-dev-{group_id[:16]}-s{shard}-job.json'
            if not pointer.exists():continue
            plan=Path(json.loads(pointer.read_text())['plan']);receiptfile=plan.parent/'retrieval.json'
            if not receiptfile.exists():continue
            receipt=json.loads(receiptfile.read_text())
            if receipt['exit_code']!=0:continue
            if receipt.get('full_oss_readback_verified')is not True:raise ValueError('Unverified control receipt')
            report=json.loads((plan.parent/'retrieved/output/eval-complete.json').read_text())
            if (report['role']!='dev'or report['group']!=group or report['artifact_sha256']!=artifact['sha256']
                    or report['final_manifest_sha256']!=final_sha or report['split_sha256']!=registry['split_sha256']
                    or report['shard']!=shard or report['shards']!=8 or report['paid_API_requests']!=0
                    or [r['task_id']for r in report['rows']]!=task_ids[shard::8]):raise ValueError('Dev shard metadata changed')
            filename=cache/f'{group_id}-s{shard}-{receipt["archive_sha256"]}.json'
            if filename.exists():part=json.loads(filename.read_text())
            else:
                part=shard_metrics(report,receipt,definition_sha);write(filename,part)
                print(json.dumps({'metrics_group':group,'completed_shard':shard,'raw_archives_verified':len(part['raw_archive_sha256'])}),flush=True)
            if (part['source_control_archive_sha256']!=receipt['archive_sha256']or part['metric_definition_sha256']!=definition_sha
                    or part['raw_archives_full_oss_readback_verified']is not True):raise ValueError('Metrics cache provenance changed')
            for row in part['rows']:
                if row['category']!=categories[row['task_id']]:raise ValueError('Dev category changed')
            rows+=part['rows'];proofs.append({k:part[k]for k in ('shard','source_control_archive_sha256','raw_archive_sha256')})
        if len({r['task_id']for r in rows})!=len(rows):raise ValueError('Duplicated dev metric identities')
        groups[group]={'complete':len(rows)==120,'artifact_sha256':artifact['sha256'],'overall':summarize(rows),
            'categories':{c:summarize([r for r in rows if r['category']==c])for c in CATEGORIES}}
        if groups[group]['complete']and any(v['tasks']!=30 for v in groups[group]['categories'].values()):raise ValueError('Expected 30 dev tasks per official category')
        all_receipts[group]=proofs
    expected_groups=3 if decision_focused else 9
    complete=len(groups)==expected_groups and all(v['complete']for v in groups.values())
    result={'status':'complete_report_and_pause_required'if complete else'metrics_in_progress','time':time.time(),
        'role':'dev','final_manifest_sha256':final_sha,'split_sha256':registry['split_sha256'],
        'metric_definition_sha256':definition_sha,'definitions':DEFINITIONS,'groups':groups,'source_archives':all_receipts,
        'tasks_verified':sum(g['overall']['tasks']for g in groups.values()),'expected_tasks':expected_groups*120,
        'test_tasks_read':0,'test_release_requested':False,'new_model_inference_requests':0,
        'paid_API_requests':0,'raw_local_files_created':0,'model_or_scientific_configuration_changed':False}
    if only_group:
        if only_group not in groups:raise ValueError('Unknown final group')
        write(LOCAL/'dev-metrics-smoke.json',result)
    else:write(ROOT/'evidence/bfcl_v4_mt'/('df-v1-dev-metrics.json'if decision_focused else'thinking-dev-metrics.json'),result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--group');p.add_argument('--decision-focused',action='store_true');a=p.parse_args()
    name='bfcl-df-v1'if a.decision_focused else'bfcl-main4'
    with (LOCAL/f'{name}-dev-metrics.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/f'{name}-dev-metrics-process.json',{'pid':os.getpid()})
        while True:
            if a.decision_focused and not (ROOT/'evidence/bfcl_v4_mt/df-v1-final-groups.json').exists():
                print(json.dumps({'status':'waiting_for_DF_final_registry'}),flush=True)
                if a.once:return
                time.sleep(600);continue
            r=analyze(a.group,decision_focused=a.decision_focused);print(json.dumps({k:r[k]for k in ('status','tasks_verified','raw_local_files_created','new_model_inference_requests')}),flush=True)
            if a.once or a.group or r['status']=='complete_report_and_pause_required':return
            time.sleep(600)


if __name__=='__main__':main()
