from pathlib import Path
import json,subprocess,tarfile,concurrent.futures,shutil,collections
root=Path('runs/diag-d5-v2/teacher-resample-32b-v1');outputs=root/'outputs';outputs.mkdir(exist_ok=True);allowed={json.loads(l)['probe_id'] for l in (root/'inputs.jsonl').read_text().splitlines()}
def f(folder):
 p=json.loads((folder/'plan.json').read_text());s=folder/'status-latest.json';x=subprocess.run(['ossutil','cp',p['status_object'],str(s),'-f'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);status=json.loads(s.read_text()) if x.returncode==0 else {'stage':'no_oss'}
 if status['stage'] in ('generation_progress','finished','bootstrap_failed'):
  dest=folder/'result-latest.tar.gz';x=subprocess.run(['ossutil','cp',p['result_object'],str(dest),'-f'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  if x.returncode==0:
   d=folder/'retrieved';d.mkdir(exist_ok=True)
   with tarfile.open(dest) as t:t.extractall(d,filter='data')
   for path in (d/'output/teacher').glob('*.json'):
    if path.stem in allowed:
     target=outputs/path.name
     if target.exists():assert target.read_bytes()==path.read_bytes()
     else:shutil.copy2(path,target)
 return {'shard':folder.name,**status}
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as e:rows=list(e.map(f,sorted((root/'jobs').glob('w*'))))
(root/'monitor-latest.json').write_text(json.dumps(rows,indent=2));print('STAGES',dict(collections.Counter(r['stage'] for r in rows)),'OUTPUTS',len(list(outputs.glob('*.json'))));print('ERRORS',[r for r in rows if r.get('exit_code',0)!=0 or r['stage']=='bootstrap_failed'])
