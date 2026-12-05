"""280 resident actors; exact 1200 new train tasks, 4-5 tasks per GPU."""
import json
from pathlib import Path
import subprocess
import sys
from prepare_webshop_ext import freeze,prepare,RUN,EV,write

def main():
    freeze();queue=json.loads((RUN/'queue.json').read_text())
    # Use all 12 basic cards, then 268 elastic cards. Every request is legal.
    sizes=[8,4]+[8]*33+[4];assert sum(sizes)==280
    offset=0;actors=0;assignments=[]
    for number,gpus in enumerate(sizes):
        extra=min(gpus,max(0,80-actors));count=4*gpus+extra
        items=[{'task_id':t,'split':'train','mode':'no-think','collect':True}
            for t in queue['new_train_cohort'][offset:offset+count]]
        assignments.append({'job':number,'gpus':gpus,'items':items})
        offset+=count;actors+=gpus
    assert offset==1200 and actors==280
    schedule=RUN/'schedule.json'
    if schedule.exists():assert json.loads(schedule.read_text())==assignments
    else:write(schedule,assignments)
    for job in assignments:
        folder=prepare(job['job'],job['gpus'],job['items'])
        if (folder/'receipt.json').exists():continue
        raw=subprocess.check_output(['curl','--noproxy','*','-fsSG','--connect-timeout','8','--max-time','30',
            'https://nebula-api.example.invalid/queue/queue_nop','--data-urlencode',
            'queue_list=["your-mi308x-queue"]'],text=True)
        q=json.loads(raw)['data']['your-mi308x-queue']
        basic=q['guarantee_queue_detail']['free']['gpu'];shared=q['shared_queue_detail']['resource_free']['gpu']
        kind='instant' if job['job']<2 and basic>=job['gpus'] else 'queuing'
        if (basic if kind=='instant' else shared)<job['gpus']:
            print(json.dumps({'status':'waiting_for_available_capacity','next_job':job['job']}),flush=True);return
        subprocess.run([sys.executable,'scripts/nebula/launch_webshop_job.py','--folder',str(folder),
            '--job-type',kind],check=True)
    write(EV/'submission-summary.json',{'jobs':len(assignments),'gpu_actors':actors,'tasks':offset,
        'tasks_per_actor':[4,5],'dev_tasks':0,'training_started':False,'all_submitted':True})
    print(json.dumps({'status':'all_submitted','jobs':len(assignments),'gpus':actors,'tasks':offset}),flush=True)

if __name__=='__main__':main()
