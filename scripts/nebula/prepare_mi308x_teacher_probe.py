"""Create one 1–2-example MI308X teacher probe bundle without GPU credentials."""
import argparse,json,subprocess,sys,shutil,configparser
from pathlib import Path
import oss2
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);a=p.parse_args();assert 1<=a.shard<=12
 run=f'trace-d5-mi308x-teacher-probe-20261203-w{a.shard:02d}';bundle=Path('/tmp')/run;folder=ROOT/'runs/diag-d5/teacher-probe-v1'/f'w{a.shard:02d}';folder.mkdir(exist_ok=False)
 subprocess.run([sys.executable,str(ROOT/'scripts/nebula/prepare_mi308x_smoke_bundle.py'),'--bundle',str(bundle),'--run-id',run.replace('teacher-probe-','smoke-')],check=True,stdout=subprocess.DEVNULL)
 rows=[json.loads(s) for s in (ROOT/'runs/diag-d5/teacher-probe-v1/inputs.jsonl').read_text().splitlines()];assert len(rows)==20
 selected=rows[a.shard-1::12];assert 1<=len(selected)<=2
 (bundle/'inputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected));(folder/'input-ids.json').write_text(json.dumps([r['probe_id'] for r in selected]))
 shutil.copy2(ROOT/'scripts/nebula/mi308x_teacher_probe.py',bundle/'scripts/nebula/mi308x_teacher_probe.py')
 cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials'];bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket');prefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+run+'/'
 transfer=json.loads((bundle/'private-transfer.json').read_text());transfer.update(result_put=bucket.sign_url('PUT',prefix+'result.tar.gz',86400,headers={'Content-Type':'application/octet-stream'}),status_put=bucket.sign_url('PUT',prefix+'status.json',86400,headers={'Content-Type':'application/json'}));(bundle/'private-transfer.json').write_text(json.dumps(transfer))
 s=(bundle/'bootstrap.py').read_text();start=s.index('        cmd=[sys.executable');end=s.index('        with (output/',start);s=s[:start]+'''        cmd=[sys.executable,str(root/'scripts/nebula/mi308x_teacher_probe.py'),'--repo-dir',str(root),'--model-dir',str(model),'--output-dir',str(output/'probe'),'--inputs',str(root/'inputs.jsonl')]\n'''+s[end:];(bundle/'bootstrap.py').write_text(s)
 plan={'run_id':run,'bundle':str(bundle),'examples':len(selected),'result_object':'oss://trace-example-bucket/'+prefix+'result.tar.gz','status_object':'oss://trace-example-bucket/'+prefix+'status.json'};(folder/'plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps(plan))
if __name__=='__main__':main()
