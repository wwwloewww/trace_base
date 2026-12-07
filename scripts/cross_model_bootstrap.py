"""Prepare new source/data and offline weights without changing previous workers."""
import argparse,hashlib,json,os,subprocess,tarfile,urllib.request
from pathlib import Path
from zipfile import ZipFile

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    root=a.root;source=root/'source';source.mkdir(exist_ok=True,parents=True)
    with tarfile.open(root/'assets/source.tar') as tar:
        for member in tar.getmembers():assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts and (member.isfile() or member.isdir())
        tar.extractall(source)
    games=root/'games';games.mkdir(exist_ok=True)
    for name in ('train-games.zip','seen.zip','unseen.zip'):
        with ZipFile(root/'assets'/name) as z:
            assert all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in z.namelist());z.extractall(games)
    spec=json.loads(a.spec.read_text());model=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207')/a.model;model.mkdir(parents=True,exist_ok=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for entry in spec['files']:
        file=model/entry['name']
        if file.exists() and file.stat().st_size==entry['size'] and digest(file)==entry['sha256']:continue
        with opener.open(entry['url'],timeout=180) as f,file.with_suffix(file.suffix+'.pending').open('wb') as target:
            for block in iter(lambda:f.read(8*1024*1024),b''):target.write(block)
        pending=file.with_suffix(file.suffix+'.pending');assert pending.stat().st_size==entry['size'] and digest(pending)==entry['sha256'];pending.replace(file)
        print(json.dumps({'offline_asset_ready':entry['name']}),flush=True)
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
    subprocess.run(['/workspace/trace-base-closure-cuda/.venv/bin/python',str(root/'runtime/cross_model_client.py'),'--root',str(root),'--model',a.model],env=env,check=True)

if __name__=='__main__':main()
