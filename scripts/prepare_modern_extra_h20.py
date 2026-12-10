"""Prepare only three quota-admitted H20 executor bootstraps; no datasets or models."""
import argparse,base64,json,shlex,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import asset,bucket,PREFIX


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    private=ROOT/'runs/aispace-h20-extra4-20261210/private';private.mkdir(mode=0o700,exist_ok=True)
    receipt=private/'bootstrap-prepared.json'
    if receipt.exists() and not args.refresh:print('Already prepared; existing private bootstrap retained');return
    executor=asset(ROOT/'scripts/cross_model_resident_executor.py');b=bucket();commands={};boxes={}
    for slot in (6,8,9):
        name=f'slot{slot:02d}';prefix=PREFIX+'control-v2/'+name+'/'
        control={'slot':slot,'request_get':b.sign_url('GET',prefix+'request/current.json',604800),
            'status_put':b.sign_url('PUT',prefix+'status.json',604800,headers={'Content-Type':'application/json'})}
        boxes[name]={'request_object':prefix+'request/current.json','status_object':'oss://PROJECT_BUCKET/'+prefix+'status.json'}
        encoded=base64.b64encode(json.dumps(control).encode()).decode();url=b.sign_url('GET',executor['object_key'],3600)
        boot="import base64,hashlib,pathlib,subprocess,urllib.request; r=pathlib.Path('/workspace/trace-base-closure-cuda');r.mkdir(exist_ok=True,parents=True);c=r/'modern-control.json';c.write_bytes(base64.b64decode("+repr(encoded)+"));c.chmod(0o600);p=r/'modern-executor.py';data=urllib.request.build_opener(urllib.request.ProxyHandler({})).open("+repr(url)+",timeout=90).read();assert hashlib.sha256(data).hexdigest()=="+repr(executor['sha256'])+";p.write_bytes(data);log=(r/'modern-executor.log').open('ab');child=subprocess.Popen(['python3',str(p),'--root',str(r),'--control',str(c)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True);print('EXECUTOR_STARTED',child.pid)"
        commands[name]='python3 -c '+shlex.quote(boot)
    for name,value in [('bootstrap-commands.json',commands),('mailboxes.json',boxes),('bootstrap-prepared.json',{'slots':[6,8,9],'executor_sha256':executor['sha256'],'signed_capabilities_printed':False})]:
        path=private/name;path.write_text(json.dumps(value,indent=2)+'\n');path.chmod(0o600)
    print(json.dumps({'prepared_slots':[6,8,9],'slot07_excluded_personal_quota':True}))

if __name__=='__main__':main()
