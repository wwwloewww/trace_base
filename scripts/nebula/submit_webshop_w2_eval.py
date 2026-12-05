"""Submit the predeclared 500 dev episodes at up to 500-card concurrency."""
import json
from pathlib import Path
import subprocess
import sys

RUN=Path('runs/webshop/stage2_anchor_2x2');EV=Path('evidence/webshop/stage2')

def main():
    assert json.loads((EV/'training-summary.json').read_text())['all_training_complete']
    plans=sorted((RUN/'eval').glob('*/*/plan.json'),key=lambda p:(json.loads(p.read_text())['gpus'],p.parent.name,p.parent.parent.name))
    assert len(plans)==65
    basic_requested_this_pass=0
    for file in plans:
        folder=file.parent;plan=json.loads(file.read_text())
        if (folder/'receipt.json').exists():continue
        assert not (folder/'submission.log').exists(),'Inspect uncertain prior submission; never blindly duplicate'
        raw=subprocess.check_output(['curl','--noproxy','*','-fsSG','--connect-timeout','8','--max-time','30',
            'https://nebula-proxy.example.invalid/queue/queue_nop','--data-urlencode',
            'queue_list=["example_mi308x_queue"]'],text=True)
        q=json.loads(raw)['data']['example_mi308x_queue']
        basic=q['guarantee_queue_detail']['free']['gpu'];shared=q['shared_queue_detail']['resource_free']['gpu']
        # Completed basic jobs release capacity; historical receipts are not
        # current occupancy. Reserve within this pass against snapshot lag.
        pool='instant' if basic-basic_requested_this_pass>=plan['gpus'] else 'queuing'
        if (basic if pool=='instant' else shared)<plan['gpus']:
            print(json.dumps({'status':'waiting_for_free_capacity','next':str(folder),'basic_free':basic,'shared_free':shared}),flush=True)
            continue
        result=subprocess.run([sys.executable,'scripts/nebula/launch_webshop_job.py','--folder',str(folder),'--job-type',pool])
        if result.returncode:
            # The launcher rechecks capacity. A race before CLI invocation is
            # safe to defer; an uncertain submitted job must be inspected.
            assert not (folder/'submission.log').exists(),'Submission may have reached CLI; inspect before retry'
            print(json.dumps({'status':'capacity_changed_before_cli','deferred':str(folder)}),flush=True)
        elif pool=='instant':basic_requested_this_pass+=plan['gpus']
    receipts=[json.loads(p.read_text()) for p in sorted((RUN/'eval').glob('*/*/receipt.json'))]
    (EV/'eval-submission-summary.json').write_text(json.dumps({'jobs':receipts,'all_submitted':len(receipts)==65,
        'total_gpus_requested':sum(r['gpus'] for r in receipts),'episodes':500},indent=2)+'\n')

if __name__=='__main__':main()
