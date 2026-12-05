"""Submit the frozen remaining W1 cohorts using live basic and shared capacity."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,default=Path('runs/webshop/stage1_baseline_and_pools'))
    p.add_argument('--dependencies',type=Path,default=Path('work/webshop/linux-dependencies-asset.json'));a=p.parse_args()
    manifest=json.loads(Path('manifests/webshop_stage1.json').read_text())
    choice=json.loads(Path('evidence/webshop/stage1/decoding-choice.json').read_text())
    assert choice['mode']=='no-think','Collection requires greedy roots; a thinking-mode selection needs explicit protocol resolution.'
    completed_probe=a.run_dir/'w-probe-v1/retrieved/output/smoke/completed.json'
    assert json.loads(completed_probe.read_text())['passed'],'Validate the real multi-GPU entry before full submission'
    jobs=[]
    items=[{'task_id':t,'split':'train','mode':choice['mode'],'collect':True} for t in manifest['train_cohort']]
    items += [{'task_id':t,'split':'dev','mode':choice['mode']} for t in manifest['dev_cohort'][10:]]
    queue=a.run_dir/'frozen-main-items.json'
    if queue.exists():assert json.loads(queue.read_text())==items
    else:queue.write_text(json.dumps(items,indent=2)+'\n')
    offset=0;number=0;basic_reserved=0
    while offset<len(items):
        folder=a.run_dir/f'w-main-{number:03d}'
        if (folder/'receipt.json').exists():
            spec=json.loads((folder/'plan.json').read_text())
            assert items[offset:offset+len(spec['items'])]==spec['items']
            receipt=json.loads((folder/'receipt.json').read_text())
            if receipt['job_type']=='instant':basic_reserved+=spec['gpus']
            offset+=len(spec['items']);number+=1;continue
        raw=subprocess.check_output(['curl','--noproxy','*','-fsSG','--connect-timeout','8','--max-time','30',
            'https://nebula-api.example.invalid/queue/queue_nop','--data-urlencode',
            'queue_list=["your-mi308x-queue"]'],text=True)
        q=json.loads(raw)['data']['your-mi308x-queue']
        basic=min(int(q['guarantee_queue_detail']['free']['gpu']),
            max(0,int(q['guarantee_queue_detail']['quota']['gpu'])-basic_reserved))
        shared=int(q['shared_queue_detail']['resource_free']['gpu'])
        kind='instant' if basic else 'queuing';free=basic if basic else shared
        if not free:
            print(json.dumps({'status':'waiting_for_capacity','remaining_items':len(items)-offset}),flush=True);return
        gpus=max(n for n in (1,2,4,8) if n<=min(8,free,len(items)-offset))
        subset=items[offset:offset+gpus]
        specfile=Path('work/webshop')/f'main-{number:03d}-items.json'
        specfile.write_text(json.dumps(subset,indent=2)+'\n')
        if not folder.exists():
            subprocess.run([sys.executable,'scripts/nebula/prepare_webshop_job.py','--folder',str(folder),
                '--run-id',f'trace-webshop-w1-main-{number:03d}','--items',str(specfile),
                '--gpus',str(gpus),'--dependencies',str(a.dependencies)],check=True)
        else:
            plan=json.loads((folder/'plan.json').read_text());assert plan['items']==subset and plan['gpus']==gpus
        subprocess.run([sys.executable,'scripts/nebula/launch_webshop_job.py','--folder',str(folder),'--job-type',kind],check=True)
        if kind=='instant':basic_reserved+=gpus
        offset+=gpus;number+=1
    print(json.dumps({'status':'all_submitted','jobs':number,'items':offset}),flush=True)

if __name__=='__main__':main()
