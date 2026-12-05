"""Submit one prepared TRACE MI308X single-worker job once, retaining its receipt."""
import argparse,json,os,re,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--job-type',choices=('instant','queuing'),default='queuing');a=p.parse_args();plan=json.loads((a.folder/'plan.json').read_text());assert plan['run_id'].startswith(('trace-d5-mi308x-', 'trace-alfworld-'))
 bundle=Path(plan['bundle']);assert (bundle/'bootstrap.py').is_file() and (bundle/'cluster.json').is_file()
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env['NEBULA_USER_ID']='100001'
 gpu, cpu, memory = 1, 16, 98304
 if plan['run_id'].startswith('trace-alfworld-'):
  worker = json.loads((bundle/'cluster.json').read_text())['worker']
  gpu, cpu, memory = worker['gpu']//100, worker['cpu']//100, worker['memory']
  assert gpu in (1,8) and cpu>0 and memory>0
 cmd=['nebula-cli','run','mdl','--nebula_project','example_research_queue','--nebula_work_dir',str(bundle),'--queue','example_research_queue_308x','--worker_count','1','--worker_gpu',str(gpu),'--worker_cpu',str(cpu),'--worker_memory',str(memory),'--algo_name','pytorch2100','--entry','bootstrap.py','--job_name',plan['run_id'],'--max_failover_times','0','--public_pool_job_type='+a.job_type]
 with (a.folder/'submission.log').open('xb') as log:result=subprocess.run(cmd,env=env,stdout=log,stderr=log)
 result.check_returncode();ids=re.findall(r'Instance started: (\w+)',(a.folder/'submission.log').read_text());assert len(ids)==1
 receipt={'run_id':plan['run_id'],'task_id':ids[0],'job_type':a.job_type,'status':'submitted'};(a.folder/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
