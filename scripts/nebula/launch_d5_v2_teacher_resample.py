from pathlib import Path
import json,subprocess,os,time
root=Path('runs/diag-d5-v2/teacher-resample-32b-v1');rows=[json.loads(x) for x in (root/'inputs.jsonl').read_text().splitlines()];assert len(rows)==96 and len({r['probe_id'] for r in rows})==96
shards=root/'shards';shards.mkdir(exist_ok=True);jobs=root/'jobs';jobs.mkdir(exist_ok=True);env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env['PYTHONPATH']='src'
for i in range(32):
 f=shards/f'w{i+1:02d}.jsonl';f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows[i::32]));folder=jobs/f'w{i+1:02d}'
 if not (folder/'plan.json').exists():
  subprocess.run(['.venv/bin/python','scripts/nebula/prepare_mi308x_32b_oss_job.py','--run-id',f'trace-d5-mi308x-32b-v2-resample-w{i+1:02d}','--folder',str(folder),'--inputs',str(f),'--mode','teacher','--batch-size','1','--backend','efficient'],env=env,check=True,stdout=subprocess.DEVNULL)
  p=json.loads((folder/'plan.json').read_text());bootstrap=Path(p['bundle'])/'bootstrap.py';s=bootstrap.read_text().replace('timeout=2400','timeout=28800');bootstrap.write_text(s);p.update(stage='d5_v2_teacher_resample',batch_size=1,examples=3,max_new_tokens=4096,thinking=True,deadline_seconds=28800,student_messages_unchanged=True);(folder/'plan.json').write_text(json.dumps(p,indent=2))
remaining=[f for f in sorted(jobs.glob('w*')) if not (f/'receipt.json').exists()]
for pool in ['instant','queuing']:
 for attempt in range(2):
  x=subprocess.run(['nebula-cli','queue','list','--project','example_research_queue','--output','json'],env=env,capture_output=True,text=True)
  try:q=json.loads(x.stdout);break
  except:
   if attempt:raise
 (root/(f'{pool}-pools-{int(time.time())}.json')).write_text(x.stdout);print('POOL',pool,q[0]['guarantee'],q[0]['shared'],q[0]['elastic'],flush=True)
 cap=int(q[0]['guarantee']['free']['gpu']) if pool=='instant' else int(q[0]['shared']['resource_free']['gpu'])
 # All legacy unwanted tasks terminal; these are fresh batches and prior pool submissions differ.
 for folder in remaining[:cap]:
  subprocess.run(['.venv/bin/python','scripts/nebula/launch_mi308x_prepared_job.py','--folder',str(folder),'--job-type',pool],env=env,check=True)
 remaining=[f for f in remaining if not (f/'receipt.json').exists()]
print('SUBMITTED',32-len(remaining),'PENDING',len(remaining),flush=True)
