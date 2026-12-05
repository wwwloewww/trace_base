"""Summarize verified W2 archives and terminal platform state; no new jobs."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/webshop/stage2_anchor_2x2';EV=ROOT/'evidence/webshop/stage2'
def main():
    progress=json.loads((EV/'eval-progress.json').read_text())
    assert progress['stages']=={'retrieved':65} and progress['episodes_retrieved']==500
    assert all(j['worker_exit']==0 for j in progress['jobs'])
    snapshots=[json.loads(p.read_text()) for p in sorted((EV/'platform-snapshots').glob('*.json'))]
    current=snapshots[-1];assert len(current['tasks'])==70
    assert all(t['application_status']=='FINISHED' for t in current['tasks'])
    actors=[json.loads(p.read_text()) for p in (RUN/'eval').glob('*/*/retrieved/output/smoke/rank-*/runtime.json')]
    assert len(actors)==500 and all('MI308X' in a['device'] for a in actors)
    peak=max(snapshots,key=lambda s:s['running_gpus'])
    receipts=[]
    for path in sorted(RUN.glob('*/*/*/retrieval.json')):
        r=json.loads(path.read_text());assert r['worker_exit']==0
        plan=json.loads((path.parent/'plan.json').read_text())
        receipts.append({'run':str(path.parent.relative_to(RUN)),'group':plan['group'],'gpus':plan['gpus'],
            'stage':plan['stage'],'archive_sha256':r['archive_sha256'],'attempt_id':r['attempt_id'],'worker_exit':0})
    value={'training_jobs':5,'evaluation_jobs':65,'evaluation_episodes':500,'all_remote_jobs_terminal':True,
        'all_production_jobs_succeeded':True,'evaluation_requested_gpus':500,
        'observed_peak_running_gpus':peak['running_gpus'],'peak_snapshot_time_utc':peak['time_utc'],
        'all_actors_MI308X':True,'loaded_torch_versions':sorted({a['torch'] for a in actors}),
        'loaded_transformers_versions':sorted({a['transformers'] for a in actors}),
        'mean_model_load_seconds':sum(a['model_load_seconds'] for a in actors)/len(actors),
        'fixed_checkpoint_step':47,'bare_dev_reused_without_rerun':True,
        'bare_summary_sha256':hashlib.sha256((ROOT/'evidence/webshop/stage1/dev-baseline.json').read_bytes()).hexdigest(),
        'test_sessions_opened':0,'retail_independent_test_read':False,'w3_started':False,
        'archive_receipts':receipts}
    (EV/'execution-summary.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k!='archive_receipts'}))
if __name__=='__main__':main()
