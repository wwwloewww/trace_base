"""Submit one prepared MI308X teacher-probe shard exactly once."""
import argparse,json,os,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--version',type=int,choices=(1,2),default=1);a=p.parse_args();assert 1<=a.shard<=(6 if a.version==2 else 12)
 folder=ROOT/f'runs/diag-d5/teacher-probe-v{a.version}'/f'w{a.shard:02d}';plan=json.loads((folder/'plan.json').read_text());env={k:v for k,v in os.environ.items() if k.lower() not in ('https_proxy','http_proxy','all_proxy')};env['NEBULA_USER_ID']='100001'
 cmd=['nebula-cli','run','mdl','--nebula_project','example_research_queue','--nebula_work_dir',plan['bundle'],'--queue','example_research_queue_308x','--worker_count','1','--worker_gpu','1','--worker_cpu','16','--worker_memory','98304','--algo_name','pytorch2100','--entry','bootstrap.py','--job_name',plan['run_id'],'--max_failover_times','0']
 with (folder/'submission.log').open('xb') as out:result=subprocess.run(cmd,env=env,stdout=out,stderr=out)
 result.check_returncode();ids=re.findall(r'Instance started: (\w+)',(folder/'submission.log').read_text());assert len(ids)==1
 receipt={'run_id':plan['run_id'],'task_id':ids[0],'status':'submitted'};(folder/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
