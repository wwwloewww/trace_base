"""Freeze train-only failure and shared-anchor candidates; does not authorize caching."""
import hashlib,json
from pathlib import Path


def rank(row):
    return hashlib.sha256(('d5-full-v1:'+row['id']).encode()).hexdigest()


def main():
    labels={}
    for path in sorted(Path('runs/diag-d5/skill-labels-v1').glob('*/labels.json')):
        data=json.loads(path.read_text())
        for row in data['turns']:labels[(data['source'],row['message_index'])]=row
    candidates=[json.loads(line) for line in Path('runs/diag-d5/turn-data-v1/turn_candidates.jsonl').read_text().splitlines()]
    if len(candidates)!=1316 or len(labels)!=1316:raise ValueError('requires full frozen label coverage')
    failures=[];buckets={}
    for row in candidates:
        if row['split']!='train_demo':raise ValueError('train-only candidates required')
        verdict=labels[(row['source'],row['message_index'])]
        for skill in ('A','B'):
            if verdict[skill]['label']=='fail':
                failures.append({**row,'kind':'failure','skill':skill,'hindsight':verdict[skill]['hindsight'],
                    'label_evidence':verdict[skill],'status':'requires_teacher_generation_and_correction_verification'})
        if row['episode_success'] and all(verdict[k]['label'] in ('pass','not_applicable') for k in ('A','B')):
            buckets.setdefault(row['task_id'],[]).append({**row,'kind':'anchor','skill':'shared',
                'label_evidence':{k:verdict[k] for k in ('A','B')},'hindsight':'',
                'status':'requires_bare_full_thinking_generation_and_action_validation'})
    for bucket in buckets.values():bucket.sort(key=rank)
    anchors=[]
    while len(anchors)<250:
        added=False
        for task in sorted(buckets):
            if buckets[task]:anchors.append(buckets[task].pop(0));added=True
            if len(anchors)==250:break
        if not added:raise ValueError('insufficient valid success anchors')
    failures.sort(key=lambda row:(row['skill'],rank(row)))
    output=Path('runs/diag-d5/distillation-candidates-v1');output.mkdir(exist_ok=True)
    hashes={}
    for name,rows in [('failures',failures),('anchors',anchors)]:
        payload=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows)
        path=output/(name+'.jsonl')
        if path.exists() and path.read_text()!=payload:raise ValueError('frozen selection changed')
        path.write_text(payload);hashes[name]=hashlib.sha256(payload.encode()).hexdigest()
    summary={'failure_candidates':{k:sum(r['skill']==k for r in failures) for k in ('A','B')},
        'anchor_candidates':len(anchors),'anchor_tasks':len({r['task_id'] for r in anchors}),
        'hashes':hashes,'status':'candidate_selection_only; teacher_quality_gate_pending; cache_and_training_not_started',
        'failure_targets':'regenerate full thinking+corrected action; verify before inclusion',
        'anchor_targets':'regenerate bare full thinking+action; verify before inclusion',
        'student_input':'student_system plus messages prefix only; no hindsight/rules/future/tool result of target',
        'independent_test_read':False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
