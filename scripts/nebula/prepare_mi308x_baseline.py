"""Prepare disjoint MI308X baseline resident bundles using scoped OSS RPC."""
import argparse, configparser, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
import oss2
from trace_base.cli import load_config
from trace_base.student_protocol import inference_identity
from trace_base.storage import digest
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True)
 p.add_argument('--d5-adapter',type=Path);p.add_argument('--training-identity')
 p.add_argument('--study-name');p.add_argument('--eval-config');a=p.parse_args()
 assert 1<=a.shard<=12
 if any((a.d5_adapter,a.training_identity)) and not all((a.d5_adapter,a.training_identity,a.study_name)):
  raise ValueError('adapter, training identity and unique study name required together')
 if a.eval_config and not a.study_name:raise ValueError('custom evaluation requires a unique study name')
 if a.study_name and not re.fullmatch(r'[a-z0-9-]+',a.study_name):raise ValueError('simple study name required')
 study=a.study_name or 'baseline'
 run=f'trace-d5-mi308x-{a.study_name or "base-20261203"}-w{a.shard:02d}'
 bundle=Path('/tmp')/run; folder=ROOT/'runs/diag-d5/mi308x'/study/f'w{a.shard:02d}'
 folder.mkdir(parents=True,exist_ok=False); controller=folder/'controller';controller.mkdir(mode=0o700)
 bootstrap_run=run.replace('trace-d5-mi308x-','trace-d5-mi308x-smoke-',1)
 subprocess.run([sys.executable,str(ROOT/'scripts/nebula/prepare_mi308x_smoke_bundle.py'),'--bundle',str(bundle),'--run-id',bootstrap_run],check=True,stdout=subprocess.DEVNULL)
 cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials']
 bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket')
 prefix='visual-intelligence/example-namespace/trace-base/student-rpc/'+run+'/'
 def sign(direction,method):return [bucket.sign_url(method,prefix+direction+'/current.json',86400,headers={'Content-Type':'application/octet-stream'} if method=='PUT' else None)]
 for path,data in [(bundle/'mailbox.json',{'request_get':sign('request','GET'),'response_put':sign('response','PUT')}),(controller/'mailbox.json',{'request_put':sign('request','PUT'),'response_get':sign('response','GET')})]:
  path.write_text(json.dumps(data));path.chmod(0o600)
 (bundle/'ready-url.txt').write_text(bucket.sign_url('PUT',prefix+'ready.json',86400,headers={'Content-Type':'application/octet-stream'}));(bundle/'ready-url.txt').chmod(0o600)
 config_path=a.eval_config or ('configs/diag-d5-rollout.toml' if a.d5_adapter else 'configs/diag-d2-4.toml')
 config=load_config(str(ROOT/config_path))
 identity=json.loads((ROOT/'runs/diag-d2/smoke4096/w1/controller/student-identity.json').read_text());identity.update(inference_identity(config))
 assert identity['weight_manifest_hash']==digest(json.loads((ROOT/'manifests/student_weights.json').read_text()))
 candidate_id=None
 if a.d5_adapter:
  from safetensors import safe_open
  from safetensors.torch import load_file
  import torch
  with safe_open(str(a.d5_adapter),framework='pt',device='cpu') as handle:meta=handle.metadata()
  if meta.get('identity')!=a.training_identity or meta.get('format')!='d5-adapter-v1':raise ValueError('adapter metadata mismatch')
  carrier=meta['carrier'];state=load_file(str(a.d5_adapter))
  if carrier not in ('soft_prompt','kv_prefix','lora'):raise ValueError('unknown carrier')
  if not state or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in state.values()):raise ValueError('invalid adapter tensors')
  descriptor={'format':'d5-candidate-v1','carrier':carrier,'components':[{'sha256':hashlib.sha256(a.d5_adapter.read_bytes()).hexdigest(),'training_identity':a.training_identity}]}
  candidate_id=digest(descriptor)
  h=hashlib.sha256()
  if carrier=='soft_prompt':h.update(state['prompt'].numpy().tobytes())
  else:
   for name,tensor in sorted(state.items()):
    value=tensor.contiguous();h.update(name.encode());h.update(str((tuple(value.shape),value.dtype)).encode());h.update(value.view(torch.uint8).numpy().tobytes())
  identity.update(module_ids=[candidate_id],use_prompt=True,prompt_sha256=h.hexdigest())
  if carrier!='soft_prompt':identity['carrier']=carrier
  shutil.copy2(a.d5_adapter,bundle/'d5-adapter.safetensors')
  (folder/'candidate.json').write_text(json.dumps(descriptor,indent=2))
 (controller/'student-identity.json').write_text(json.dumps(identity,indent=2))
 (bundle/'configs').mkdir();shutil.copy2(ROOT/config_path,bundle/config_path)
 if config['student'].get('text_package_path'):
  package=Path(config['student']['text_package_path'])
  if package.is_absolute() or '..' in package.parts:raise ValueError('repository-relative package required')
  (bundle/package).parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(ROOT/package,bundle/package)
 shutil.copy2(ROOT/'manifests/student_weights.json',bundle/'manifests/student_weights.json')
 shutil.copy2(ROOT/'scripts/run_student_rpc_worker.py',bundle/'scripts/run_student_rpc_worker.py')
 worker=(bundle/'scripts/run_student_rpc_worker.py').read_text();worker=worker.replace('import argparse','import sys\nif sys.version_info < (3,11):\n    import tomli\n    sys.modules["tomllib"] = tomli\nimport common_io\nimport torch\nassert torch.version.hip and torch.cuda.device_count() == 1\nassert "308" in torch.cuda.get_device_name(0)\ntorch.backends.cuda.enable_flash_sdp(False)\ntorch.backends.cuda.enable_mem_efficient_sdp(False)\ntorch.backends.cuda.enable_math_sdp(True)\nimport argparse',1)
 (bundle/'scripts/run_student_rpc_worker.py').write_text(worker)
 transfer=json.loads((bundle/'private-transfer.json').read_text());outprefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+run+'/'
 transfer.update(result_put=bucket.sign_url('PUT',outprefix+'result.tar.gz',86400,headers={'Content-Type':'application/octet-stream'}),status_put=bucket.sign_url('PUT',outprefix+'status.json',86400,headers={'Content-Type':'application/json'}))
 (bundle/'private-transfer.json').write_text(json.dumps(transfer))
 bootstrap=(bundle/'bootstrap.py').read_text();start=bootstrap.index('        cmd=[sys.executable');end=bootstrap.index('        with (output/',start)
 bootstrap=bootstrap[:start]+f'''        cmd=[sys.executable,str(root/'scripts/run_student_rpc_worker.py'),'--run-id',{run!r},'--weights',str(model),'--output',str(output/'student'),'--config','configs/diag-d2-4.toml','--mailbox',str(root/'mailbox.json'),'--ready-url-file',str(root/'ready-url.txt'),'--persistent']\n'''+bootstrap[end:]
 bootstrap=bootstrap.replace('root = Path(__file__).resolve().parent','root = Path(__file__).resolve().parent\n    os.chdir(root)').replace('timeout=2400','timeout=21600')
 bootstrap=bootstrap.replace("'configs/diag-d2-4.toml'",repr(config_path))
 if a.d5_adapter:
  bootstrap=bootstrap.replace("'--persistent']",f"'--persistent','--d5-adapter',str(root/'d5-adapter.safetensors'),{a.training_identity!r}]")
 (bundle/'bootstrap.py').write_text(bootstrap)
 rows=[r for r in json.loads((ROOT/'reports/diag_d2_design.json').read_text())['episodes'] if r['configuration']=='D2-4']
 assert len(rows)==60
 (folder/'schedule.json').write_text(json.dumps({'episodes':rows[(a.shard-1)*5:a.shard*5]},indent=2))
 (folder/'plan.json').write_text(json.dumps({'run_id':run,'bundle':str(bundle),'output_root':str(ROOT/'runs/diag-d5/mi308x'/(study+'-results')),'candidate_id':candidate_id,'config':config_path,'result_object':'oss://trace-example-bucket/'+outprefix+'result.tar.gz','status_object':'oss://trace-example-bucket/'+outprefix+'status.json'},indent=2))
 print(json.dumps({'run_id':run,'bundle':str(bundle),'folder':str(folder)}))
if __name__=='__main__':main()
