"""Submit the first seven prepared four-GPU replacements with separate pool snapshots."""

def main():
    import json,subprocess,sys,os,re
    from pathlib import Path
    root=Path('runs/diag-d5/carrier-study-v1/restart4gpu-segment1');plans=json.loads((root/'plans.json').read_text());env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env['NEBULA_USER_ID']='100001'
    for pool,selected in [('instant',plans[:3]),('queuing',plans[3:7])]:
     q=subprocess.run(['nebula-cli','queue','list','--project','example_research_queue','--output','json'],env=env,capture_output=True,text=True)
     try:snapshot=json.loads(q.stdout)
     except Exception:
      q=subprocess.run(['nebula-cli','queue','list','--project','example_research_queue','--output','json'],env=env,capture_output=True,text=True);snapshot=json.loads(q.stdout)
     (root/(pool+'-pool-before.json')).write_text(json.dumps(snapshot,indent=2));print('POOL',pool,{k:snapshot[0][k] for k in ('guarantee','shared','elastic')},flush=True)
     for item in selected:
      folder=Path(item['folder']);p=json.loads((folder/'plan.json').read_text());cmd=['nebula-cli','run','mdl','--nebula_project','example_research_queue','--nebula_work_dir',p['bundle'],'--queue','example_research_queue_308x','--worker_count','1','--worker_gpu','4','--worker_cpu','64','--worker_memory','393216','--algo_name','pytorch2100','--entry','bootstrap.py','--job_name',p['run_id'],'--max_failover_times','0','--public_pool_job_type='+pool]
      with (folder/'submission.log').open('xb') as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=f)
      r.check_returncode();ids=re.findall(r'Instance started: (\w+)',(folder/'submission.log').read_text());assert len(ids)==1;receipt={'run_id':p['run_id'],'task_id':ids[0],'job_type':pool,'gpus':4,'restart_step':0,'replaces_task':p['replaces_task']};(folder/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)

if __name__ == "__main__":
    main()
