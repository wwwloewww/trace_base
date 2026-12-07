"""Download pinned public model files, verify them, and stream them into project OSS."""
import argparse,concurrent.futures,hashlib,http.client,json,os,urllib.parse,urllib.request
from pathlib import Path

ROOT=Path('/workspace/trace-base-closure-cuda')

def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);a=p.parse_args();spec=json.loads(a.spec.read_text())
    out=Path(os.environ['TRACE_JOB_OUTPUT'])
    model=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207')/spec['model'];model.mkdir(parents=True,exist_ok=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def one(entry):
        file=model/entry['name'];size=entry['size'];expected=entry['sha256']
        def digest(path):
            h=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
            return h.hexdigest()
        if not file.exists() or file.stat().st_size!=size or digest(file)!=expected:
            error=None
            for url in entry['download_urls']:
                try:
                    with opener.open(url,timeout=180) as source,file.with_suffix(file.suffix+'.pending').open('wb') as target:
                        for block in iter(lambda:source.read(8*1024*1024),b''):target.write(block)
                    pending=file.with_suffix(file.suffix+'.pending');assert pending.stat().st_size==size and digest(pending)==expected
                    pending.replace(file);error=None;break
                except Exception as e:error=type(e).__name__
            if error:raise RuntimeError('All pinned download sources failed for '+entry['name']+': '+error)
        if entry.get('git_blob_id'):
            h=hashlib.sha1();h.update(('blob '+str(size)+'\0').encode());h.update(file.read_bytes());assert h.hexdigest()==entry['git_blob_id']
        parsed=urllib.parse.urlsplit(entry['put_url']);connection=http.client.HTTPSConnection(parsed.hostname,timeout=180,blocksize=1024*1024)
        with file.open('rb') as source:connection.request('PUT',parsed.path+'?'+parsed.query,body=source,headers={'Content-Type':'application/octet-stream','Content-Length':str(size)})
        result=connection.getresponse();assert result.status==200;result.read();connection.close()
        h=hashlib.sha256();readback_size=0
        with opener.open(entry['get_url'],timeout=180) as source:
            for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block);readback_size+=len(block)
        assert readback_size==size and h.hexdigest()==expected
        record={k:entry[k] for k in ('name','object_key','size','sha256')};record['full_readback_verified']=True
        (out/(entry['name']+'.asset.json')).write_text(json.dumps(record)+'\n')
        print(json.dumps({'model':spec['model'],'asset_verified':entry['name'],'bytes':size}),flush=True);return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:assets=list(executor.map(one,spec['files']))
    (out/'model-assets.json').write_text(json.dumps({'repo_id':spec['repo_id'],'revision':spec['revision'],'files':{r['name']:r for r in assets},'offline_ready':True})+'\n')
    print('Pinned model assets fully archived and read back; worker retains its GPU',flush=True)

if __name__=='__main__':main()
