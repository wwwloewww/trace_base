"""Recoverable local Retail controller for one approved Stage 4-a GPU session."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from trace_base.storage import Store,digest
from trace_base.providers import Bailian,Unpriced,ProviderError
from trace_base.reasoning_policy import role_options
from trace_base.retail import Retail
from trace_base.episodes import run_student_episode,student_trajectory
from trace_base.student_rpc import RemoteStudentActor
from trace_base.student_mailbox import CLIStudentMailbox
from trace_base.frozen_opening import FrozenOpening

ROOT=Path('runs/retail/stage4a_32b')
def main(folder=None, credential=None):
    if folder is None:
        p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);a=p.parse_args()
    else:
        from types import SimpleNamespace
        a=SimpleNamespace(folder=Path(folder))
    spec=json.loads((a.folder/'stage4a.json').read_text());config=spec['config'];run=spec['run_id']
    key=credential or os.environ.get('DASHSCOPE_API_KEY')
    if not key:
        result=subprocess.run(['/usr/bin/security','find-generic-password','-s','trace-example-bailian','-a','example-user','-w'],capture_output=True,text=True)
        if result.returncode==0:key=result.stdout.strip()
    assert key,'missing local API credential'
    ready=CLIStudentMailbox(run,ready=True)
    deadline=time.monotonic()+21600;value=None
    while time.monotonic()<deadline:
        value=ready.receive(0,30)
        if value is not None:break
        time.sleep(5)
    assert value and value['status']=='ready','model readiness timeout'
    identity=value['student_identity']
    assert identity['model_id']=='Qwen/Qwen3-32B' and identity['revision']=='9216db5781bf21249d130ec9da846c4624c16137'
    assert identity['use_prompt'] is False and identity['enable_thinking'] and identity['max_new_tokens']==4096
    assert identity['sampling']=={'temperature':.6,'top_p':.95,'top_k':20}
    store=Store(a.folder/'controller.sqlite',config,mock=False)
    mailbox=CLIStudentMailbox(run,reusable=True)
    traces=[]
    class Actor(RemoteStudentActor):
        def complete(self,request_id,messages,tools=None,**settings):
            try:response=super().complete(request_id,messages,tools,**settings)
            except ProviderError as exc:
                print(json.dumps({'request_id':request_id,'student_rpc_error':str(exc)}),flush=True)
                raise
            traces.append({'request_id':request_id,'student_messages':messages,'tools':tools or [],'response':response})
            return response
    student=Actor(run_id=run,identity=identity,store=store,publish=mailbox.publish,receive=mailbox.receive,max_requests=9600,timeout=3600)
    api=config['api']
    providers={role:Bailian(api['base_url'],key,api[role],Unpriced('existing user authorization; record usage'),
                 store,'candidates',timeout=1800,max_retries=2,default_input_token_limit=None,**role_options(config,role))
               for role in ('user_simulator','judge')}
    opening=FrozenOpening(providers['user_simulator'],ROOT/'frozen-openings')
    adapter=Retail('work/upstream/tau2-bench','manifests/retail_v1.json')
    try:
        for row in spec['episodes']:
            split=row['split'];task=row['task_id'];seed=row['seed'];episode_id=row['episode_id']
            assert split in ('train_demo','validation') and task in adapter.manifest['splits'][split]
            path=ROOT/'episodes'/split/(episode_id+'.json');path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                report=json.loads(path.read_text());ep=report['episode'];trajectory=report['trajectory']
                assert report['model_identity']==identity and report['config_hash']==digest(config)
            else:
                assert store.stage('episode:'+episode_id+':started') is None,'unfinished episode needs reconciliation'
                start=len(traces)
                ep=run_student_episode(adapter,student,opening,providers['judge'],store,episode_id,task,seed,
                     split=split,onpolicy_training=split=='train_demo',max_agent_calls=40,max_total_calls=80,max_seconds=3600)
                trajectory=student_trajectory(ep,episode_id,config['benchmark']['revision'],api_usage={},estimated_cost=None)
                report={'episode':ep,'trajectory':trajectory,'turn_traces':traces[start:],'model_identity':identity,'config_hash':digest(config)}
                pending=path.with_suffix('.pending');pending.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');pending.replace(path)
            print(json.dumps({'episode':episode_id,'score':trajectory['benchmark_score'],'termination':ep['termination'],'duration':ep['duration']}),flush=True)
            assert trajectory['benchmark_score'] in (0,1),'unscored episode requires recovery'
            if spec.get('collect_pools') or spec.get('label_validation'):
                from retail_stage4a_pools import label_report,collect_report
                labels=label_report(report,providers['judge'])
                if spec.get('collect_pools'):
                    collect_report(report,student,opening,providers['judge'],store,labels)
        (a.folder/'completed.json').write_text(json.dumps({'run_id':run,'episodes':[r['episode_id'] for r in spec['episodes']],
            'usage':store.usage(),'pool_collection_complete':bool(spec.get('collect_pools'))},indent=2)+'\n')
    finally:
        student.close();store.db.close()

if __name__=='__main__':main()
