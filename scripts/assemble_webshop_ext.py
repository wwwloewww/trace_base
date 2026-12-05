"""Reapply unchanged W1 strict admission to all 1400 train records."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from assemble_webshop_pools import assemble
from dormant_kv.webshop_env import TaskGate,canonical

ROOT=Path.cwd();OLD=ROOT/'runs/webshop/stage1_baseline_and_pools'
RUN=ROOT/'runs/webshop/stage1_ext_collect';EV=ROOT/'evidence/webshop/stage1_ext'

class CombinedTrainGate:
    def __init__(self,base,cohort):
        self.base=base;self.expected=set(cohort);self.manifest={'train_cohort':cohort}
    def require(self,identifier,split):
        assert split=='train' and identifier in self.expected
        return self.base.require(identifier,split)

def main():
    base=TaskGate(ROOT/'manifests/webshop_stage1.json');q=json.loads((RUN/'queue.json').read_text())
    payload={k:v for k,v in q.items() if k!='queue_sha256'}
    assert hashlib.sha256(canonical(payload).encode()).hexdigest()==q['queue_sha256']
    cohort=q['old_train_cohort']+q['new_train_cohort'];assert len(set(cohort))==1400
    gate=CombinedTrainGate(base,cohort)
    files=sorted(OLD.glob('*/retrieved/output/smoke/rank-*/*-collect.json'))+sorted((RUN/'episodes').glob('*.json'))
    assert len(files)==1400
    old_hashes=json.loads((ROOT/'evidence/webshop/stage1/train-collection.json').read_text())['full_train_record_sha256']
    numeric=[];attempt_count=0
    for f in files:
        r=json.loads(f.read_text());assert r['split']=='train' and r['seed']==17
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        if r['task_id'] in old_hashes:assert digest==old_hashes[r['task_id']]
        for branch in r['attempts']:
            assert 0<=branch['score']<=1 and len(r['attempts'])<=16 and branch['depth']<=3
            assert branch['success']==(branch['score']==1.0) and not branch['thinking']
            assert branch['replayed_steps']+len(branch['turns'])<=15
            for t in branch['turns']:
                settings=t['generation']['settings'];assert settings['max_new_tokens']==96
                assert settings['do_sample']==(branch['depth']>0)
                if branch['depth']:assert settings['temperature']==.7 and settings['top_p']==.95
                assert t['reflection_injected']==(branch['depth']>0 and t is branch['turns'][0])
        for flip in r['flips']:assert r['attempts'][0]['score']<1.0
        assert len(r['flips'])<=3
        for proposal in r['reflections']:
            s=proposal['generation']['settings']
            assert s['do_sample'] and s['temperature']==.7 and s['top_p']==.95 and s['max_new_tokens']==512
        attempt_count+=len(r['attempts'])
        numeric.append({'task_id':r['task_id'],'root_score':r['attempts'][0]['score'],'root_success':r['attempts'][0]['success'],
            'attempts':len(r['attempts']),'raw_flips':len(r['flips']),'source_sha256':digest,
            'source_stage':'W1' if r['task_id'] in old_hashes else 'W1-ext'})
    wake,dorm,summary=assemble(files,gate)
    kinds={'search','click[product]','click[option]','click[Buy Now]','click[details]','click[Back/Next/Prev]'}
    assert set(summary['wake_action_types'])<=kinds and set(summary['dorm_action_types'])<=kinds
    assert len(wake)==len(dorm)
    key=lambda r:(r['task_id'],r['prefix_sha256'],r['corrected_action'])
    old_wake=[json.loads(line) for line in (OLD/'frozen-pools/wake.jsonl').read_text().splitlines()]
    merged={key(r):r for r in wake}
    assert all(merged[key(r)]==r for r in old_wake),'Original strict wake rows must survive the merge unchanged'
    output=RUN/'frozen-pools';output.mkdir(exist_ok=False)
    for name,rows in [('wake',wake),('dorm',dorm)]:
        file=output/(name+'.jsonl');file.write_text(''.join(canonical(r)+'\n' for r in rows))
        summary[name+'_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
    summary.update(attempts=attempt_count,new_train_tasks=1200,old_train_tasks=200,
        root_success_rate=summary['root_success']/1400,source_manifest_sha256=base.manifest['manifest_sha256'],
        queue_sha256=q['queue_sha256'],old_wake_preserved=True)
    for f in (output/'summary.json',EV/'pool-summary.json'):f.write_text(json.dumps(summary,indent=2)+'\n')
    (EV/'cohort-results.json').write_text(json.dumps(numeric,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
