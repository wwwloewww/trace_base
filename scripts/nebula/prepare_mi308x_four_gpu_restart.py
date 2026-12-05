"""Prepare the user-authorized from-zero four-GPU replacement attempt; never submit."""

def main():
    from pathlib import Path
    import json,shutil,configparser
    import oss2
    root=Path('runs/diag-d5/carrier-study-v1');oldroot=root/'segment1';out=root/'restart4gpu-segment1';out.mkdir();oldrows=json.loads((oldroot/'active-receipts.json').read_text());lookup={(r['carrier'],float(r['anchor_weight'])):r for r in oldrows}
    cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials'];bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket');plans=[]
    order=[(c,w) for w in (1.,.5,2.) for c in ('soft_prompt','kv_prefix','lora')]
    for i,(carrier,weight) in enumerate(order):
     previous=lookup[(carrier,weight)];oldfolder=Path(previous['folder']);p=json.loads((oldfolder/'plan.json').read_text());label=f'{carrier}-lambda{weight:g}';run=f'trace-d5-mi308x-smoke-formalA4-{label.replace("_","-").replace(".","p")}-s17-seg1-v1';b=Path('/tmp')/run;folder=out/label;folder.mkdir();shutil.copytree(p['bundle'],b);b.chmod(0o700)
     shutil.copytree('src/trace_base',b/'src/trace_base',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'));shutil.copy2('scripts/train_d5_soft_prompt.py',b/'scripts/train_d5_soft_prompt.py');shutil.copy2('scripts/nebula/mi308x_carrier_segment.py',b/'scripts/nebula/mi308x_carrier_segment.py')
     (b/'cluster.json').write_text(json.dumps({'worker':{'cpu':6400,'gpu':400,'memory':393216}}));s=(b/'bootstrap.py').read_text();s=s.replace("'--microbatch','1']","'--microbatch','1','--world-size','4']");assert "'--world-size','4'" in s;(b/'bootstrap.py').write_text(s)
     prefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+run+'/';f=b/'private-transfer.json';t=json.loads(f.read_text());t['result_put']=bucket.sign_url('PUT',prefix+'result.tar.gz',86400,headers={'Content-Type':'application/octet-stream'});t['status_put']=bucket.sign_url('PUT',prefix+'status.json',86400,headers={'Content-Type':'application/json'});f.write_text(json.dumps(t));f.chmod(0o600)
     p.update(run_id=run,bundle=str(b),result_object='oss://trace-example-bucket/'+prefix+'result.tar.gz',status_object='oss://trace-example-bucket/'+prefix+'status.json',job_type='instant' if i<3 else 'queuing',gpus=4,world_size=4,replaces_task=previous['task_id'],restart_step=0,discarded_unarchived_progress=True,engineering_validation_gate_waived_by_user=True);(folder/'plan.json').write_text(json.dumps(p,indent=2));plans.append({'folder':str(folder),'job_type':p['job_type'],'replaces_task':previous['task_id']})
    (out/'plans.json').write_text(json.dumps(plans,indent=2));print('prepared',len(plans))

if __name__ == "__main__":
    main()
