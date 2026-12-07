"""Start the fixed GPU acceptance on retained cards as each model becomes ready."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,PREFIX,asset,bucket,publish

def dispatch(model,slots):
    b=bucket();manifest=json.loads((RUN/(model+'-model-assets.json')).read_text());base=json.loads((RUN/'runtime-assets.json').read_text())
    for name in ('cross_model_policy.py','cross_model_service.py','cross_model_client.py','cross_model_bootstrap.py','cross_model_temp.py'):
        base['cross/runtime/'+name]=asset(ROOT/'scripts'/name,name)
    spec={'model':model,'revision':manifest['revision'],'files':[{'name':n,**{k:e[k] for k in ('sha256','size')},'url':b.sign_url('GET',e['object_key'],172800)} for n,e in manifest['files'].items()]}
    private=RUN/'private';file=private/(model+'-offline-load.json');file.write_text(json.dumps(spec)+'\n');file.chmod(0o600)
    key=PREFIX+'private-import/'+model+'-offline-load.json';b.put_object(key,file.read_bytes());base['cross/private/'+file.name]={'object_key':key,'size':file.stat().st_size,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    for slot in slots:
        folder=publish(slot,'cross-'+model.lower()+'-preflight-v1',base,['/workspace/trace-base-closure-cuda/.venv/bin/python','/workspace/trace-base-closure-cuda/cross/runtime/cross_model_bootstrap.py',
            '--root','/workspace/trace-base-closure-cuda/cross','--model',model,'--spec','/workspace/trace-base-closure-cuda/cross/private/'+file.name],
            timeout=7200,spec={'stage':'native multi-architecture CUDA preflight','model':model,'revision':manifest['revision'],'old_processes_and_cache_preserved':True})
        print({'slot':slot,'model':model,'preflight_published':True},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['A','B']);p.add_argument('--slots',nargs='+',type=int,required=True);a=p.parse_args();dispatch(a.model,a.slots)
