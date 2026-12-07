"""Independent batch-one model replicas on one H20; no batching or decoding changes."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path

def shard_items(items,replicas):
    if replicas not in (1,2,3) or len(items)!=len(set(items)):raise ValueError('Invalid replica layout')
    return [items[rank::replicas] for rank in range(replicas)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--replicas',type=int,choices=(1,2,3),default=2);a=p.parse_args()
    out=Path(os.environ['TRACE_JOB_OUTPUT']);spec=json.loads(a.spec.read_text());services=[];children=[]
    for rank in range(a.replicas):
        name='service' if rank==0 else f'service-replica{rank:02d}';folder=a.root/name;folder.mkdir(exist_ok=True)
        ready=folder/'ready.json';preflight=out/f'replica-{rank:02d}-preflight';preflight.mkdir(exist_ok=True)
        if not ready.exists():
            log=(folder/'worker.log').open('ab')
            child=subprocess.Popen([str(a.root/'.venv/bin/python'),str(a.root/'runtime/cuda-service-v2.py'),
                '--root',str(a.root),'--preflight-output',str(preflight),'--service-name',name],
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            children.append((child,folder,ready))
        services.append(folder)
    deadline=time.monotonic()+600
    while not all((folder/'ready.json').exists() for folder in services):
        for child,folder,ready in children:
            if not ready.exists() and child.poll() is not None:
                print((folder/'worker.log').read_text(errors='replace')[-6000:],flush=True)
                raise RuntimeError('Replica failed before preflight; GPU allocation retained')
        if time.monotonic()>deadline:raise TimeoutError('Replica startup deadline')
        time.sleep(1)
    # Extra replicas must reproduce the original service's frozen six-token result.
    original=json.loads((a.root/'jobs/preflight-v1/output/preflight.json').read_text())
    for _,folder,_ in children:
        rank=services.index(folder);actual=json.loads((out/f'replica-{rank:02d}-preflight/preflight.json').read_text())
        assert actual['passed'] and actual['generation_tokens']==original['generation_tokens']
    identities=[json.loads((folder/'ready.json').read_text()) for folder in services]
    assert len({row['device'] for row in identities})==1
    results=[]
    for rank,(folder,items) in enumerate(zip(services,shard_items(spec['items'],a.replicas))):
        shard={**spec,'id':spec['id']+f'-replica{rank:02d}','items':items,'output':str(out)}
        request=folder/'requests'/(shard['id']+'.json');request.write_text(json.dumps(shard)+'\n');results.append(folder/'results'/request.name)
    tick=0
    while not all(file.exists() for file in results):
        if tick%15==0:
            count=sum(1 for p in out.glob('*.json') if p.name not in ('completed.json','error.json','executor-result.json','replica-layout.json'))
            print(json.dumps({'stage':'evaluating','group':spec['group'],'completed':count,'expected':len(spec['items']),
                'independent_batch_one_replicas':a.replicas}),flush=True)
        tick+=1;time.sleep(2)
    assert all(json.loads(file.read_text())['passed'] for file in results),'Replica evaluation failed; preserve partial files'
    count=sum(1 for p in out.glob('*.json') if len(p.stem)==64)
    assert count==len(spec['items'])==92
    (out/'completed.json').write_text(json.dumps({**identities[0],'passed':True,'items':count,'resident_replicas':a.replicas})+'\n')
    (out/'replica-layout.json').write_text(json.dumps({'batch_size_per_replica':1,'replicas':a.replicas,
        'physical_GPU_count':1,'task_partition':'round-robin; each task once; unchanged task-local seeds','model_loads_per_replica':'one across subsequent cohorts'})+'\n')
    logs=out/'service-logs';logs.mkdir(exist_ok=True)
    for folder in services:shutil.copy2(folder/'worker.log',logs/(folder.name+'.log'))
    print('Fixed whole-92 evaluation complete; replicas remain resident',flush=True)

if __name__=='__main__':main()
