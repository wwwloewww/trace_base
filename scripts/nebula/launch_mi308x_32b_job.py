"""Submit a prebuilt, explicitly pinned one-GPU 32B job once."""
import argparse,json,os,re,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);a=p.parse_args();plan=json.loads((a.folder/'plan.json').read_text());assert plan['run_id'].startswith('trace-d5-mi308x-32b-') and plan['model_id']=='Qwen/Qwen3-32B'
 env={k:v for k,v in os.environ.items() if k.lower() not in ('https_proxy','http_proxy','all_proxy')};env['NEBULA_USER_ID']='100001'
 cmd=['nebula-cli','run','mdl','--nebula_project','example_research_queue','--nebula_work_dir',plan['bundle'],'--queue','example_research_queue_308x','--worker_count','1','--worker_gpu','1','--worker_cpu','16','--worker_memory','98304','--algo_name','pytorch2100','--entry','bootstrap.py','--job_name',plan['run_id'],'--max_failover_times','0']
 with (a.folder/'submission.log').open('xb') as out:r=subprocess.run(cmd,env=env,stdout=out,stderr=out)
 r.check_returncode();ids=re.findall(r'Instance started: (\w+)',(a.folder/'submission.log').read_text());assert len(ids)==1
 receipt={'run_id':plan['run_id'],'task_id':ids[0],'status':'submitted'};(a.folder/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
