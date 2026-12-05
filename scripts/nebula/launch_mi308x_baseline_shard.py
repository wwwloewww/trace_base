"""Submit one prebuilt MI308X resident shard and start its local coordinator."""
import argparse,json,os,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True)
 p.add_argument('--study-name',default='baseline');p.add_argument('--public-pool-job-type',choices=['instant','queuing'],default='instant')
 a=p.parse_args();assert 1<=a.shard<=12
 if not re.fullmatch(r'[a-z0-9-]+',a.study_name):raise ValueError('simple study name required')
 os.chdir(ROOT);folder=ROOT/'runs/diag-d5/mi308x'/a.study_name/f'w{a.shard:02d}';plan=json.loads((folder/'plan.json').read_text())
 if (folder/'submission.log').exists():raise ValueError('submission already attempted; inspect existing task, never retry blindly')
 env={k:v for k,v in os.environ.items() if k.lower() not in ('https_proxy','http_proxy','all_proxy')};env['NEBULA_USER_ID']='100001'
 cmd=['nebula-cli','run','mdl','--nebula_project','example_research_queue','--nebula_work_dir',plan['bundle'],'--queue','example_research_queue_308x','--worker_count','1','--worker_gpu','1','--worker_cpu','16','--worker_memory','98304','--algo_name','pytorch2100','--entry','bootstrap.py','--job_name',plan['run_id'],'--max_failover_times','0']
 cmd.extend(['--public_pool_job_type',a.public_pool_job_type])
 with (folder/'submission.log').open('xb') as out:result=subprocess.run(cmd,env=env,stdout=out,stderr=out)
 result.check_returncode();ids=re.findall(r'Instance started: (\w+)',(folder/'submission.log').read_text());assert len(ids)==1
 receipt={'run_id':plan['run_id'],'task_id':ids[0],'status':'submitted'};(folder/'receipt.json').write_text(json.dumps(receipt,indent=2))
 cmd=[str(ROOT/'.venv/bin/python'),'scripts/run_d2_persistent.py','--schedule',str(folder/'schedule.json'),'--design','reports/diag_d2_design.json','--run-id',plan['run_id'],'--controller-dir',str(folder/'controller'),'--output-root',plan['output_root']]
 if plan.get('candidate_id'):
  cmd.extend(['--d5-candidate-id',plan['candidate_id'],'--d5-config',plan['config']])
 elif plan.get('config') and plan['config'] != 'configs/diag-d2-4.toml':
  cmd.extend(['--d5-config',plan['config']])
 with (folder/'coordinator.log').open('ab') as out:process=subprocess.Popen(cmd,stdout=out,stderr=out,stdin=subprocess.DEVNULL,start_new_session=True,env={**os.environ,'PYTHONPATH':'src'})
 (folder/'coordinator-pid.json').write_text(json.dumps({'pid':process.pid,'command':cmd}));print(json.dumps({**receipt,'pid':process.pid}),flush=True)
if __name__=='__main__':main()
