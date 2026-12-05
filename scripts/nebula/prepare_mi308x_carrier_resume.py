"""Prepare a four-GPU next segment from an archived checkpoint; never submit."""
import argparse,configparser,hashlib,json,shutil
from pathlib import Path
from urllib.parse import urlparse,unquote
import oss2

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--previous-folder',type=Path,required=True);parser.add_argument('--output-folder',type=Path,required=True);args=parser.parse_args()
 old=args.previous_folder;previous=json.loads((old/'plan.json').read_text());report=json.loads((old/'retrieved/output/training/training.json').read_text());step=report['completed_steps'];assert step in (10,20);assert (old/'retrieved/output/training/state.pt').is_file();archive=old/'result.tar.gz';assert archive.is_file()
 run=previous['run_id'].replace('-seg1-','-seg'+str(step//10+1)+'-');bundle=Path('/tmp')/run;args.output_folder.mkdir(parents=True,exist_ok=False);shutil.copytree(previous['bundle'],bundle)
 shutil.copytree('src/trace_base',bundle/'src/trace_base',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'));shutil.copy2('scripts/train_d5_soft_prompt.py',bundle/'scripts/train_d5_soft_prompt.py');shutil.copy2('scripts/nebula/mi308x_carrier_segment.py',bundle/'scripts/nebula/mi308x_carrier_segment.py')
 worker=bundle/'scripts/nebula/mi308x_carrier_segment.py';text=worker.read_text().replace('import argparse,json,subprocess,sys,tarfile,shutil','import argparse,json,subprocess,sys,tarfile,shutil,os').replace(' subprocess.run(cmd,check=True)'," os.environ['NCCL_P2P_DISABLE']='1'\n print(json.dumps({'communication_environment':{'NCCL_P2P_DISABLE':'1'}}),flush=True)\n subprocess.run(cmd,check=True)");worker.write_text(text)
 assert "'--world-size','4'" in (bundle/'bootstrap.py').read_text()
 config=configparser.ConfigParser();config.read(Path.home()/'.ossutilconfig');c=config['Credentials'];bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket');transfer=json.loads((bundle/'private-transfer.json').read_text())
 for asset in transfer['assets'].values():asset['url']=bucket.sign_url('GET',unquote(urlparse(asset['url']).path).lstrip('/'),86400)
 key=previous['result_object'].split('oss://trace-example-bucket/',1)[1];sha=hashlib.sha256(archive.read_bytes()).hexdigest();transfer['assets']['d5-resume-state.tar.gz']={'url':bucket.sign_url('GET',key,86400),'size':archive.stat().st_size,'sha256':sha}
 prefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+run+'/';transfer['result_put']=bucket.sign_url('PUT',prefix+'result.tar.gz',86400,headers={'Content-Type':'application/octet-stream'});transfer['status_put']=bucket.sign_url('PUT',prefix+'status.json',86400,headers={'Content-Type':'application/json'});(bundle/'private-transfer.json').write_text(json.dumps(transfer));(bundle/'private-transfer.json').chmod(0o600)
 plan={**previous,'run_id':run,'bundle':str(bundle),'result_object':'oss://trace-example-bucket/'+prefix+'result.tar.gz','status_object':'oss://trace-example-bucket/'+prefix+'status.json','resume_step':step,'target_step':step+10,'training_identity':report['identity'],'resume_archive_sha256':sha,'stage':'prepared_waiting_complete_dev_decision','communication_environment':{'NCCL_P2P_DISABLE':'1'}};plan.pop('restart_step',None);plan.pop('discarded_unarchived_progress',None);(args.output_folder/'plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps({'run':run,'resume_step':step,'target_step':step+10,'identity':report['identity']}))
if __name__=='__main__':main()
