"""Aggregate complete development skill labels without treating NA as success."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from label_d5_turns import validate


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    design=json.loads(Path('reports/diag_d2_design.json').read_text())['episodes']
    expected={(str(r['task_id']),r['seed']) for r in design if r['configuration']=='D2-4'}
    seen=set();counts={s:Counter() for s in 'AB'};episodes=[]
    for path in sorted(a.root.glob('*/labels.json')):
        labels=json.loads(path.read_text());source=Path(labels['source']);report=json.loads(source.read_text());t=report['trajectory']
        key=(str(t['task_id']),t['seed'])
        if labels['split']!='validation' or t['split']!='validation' or key not in expected or key in seen:
            raise ValueError('wrong, repeated or unexpected development case')
        seen.add(key);messages=report['episode']['messages']
        indices=[i for i,m in enumerate(messages) if m['role']=='assistant' and any(x['role']=='user' for x in messages[:i])]
        validate(labels,indices,messages)
        row={'task_id':key[0],'seed':key[1],'benchmark_score':t['benchmark_score'],
             'termination':report['episode']['termination'],'labels_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        for skill in 'AB':
            c=Counter(turn[skill]['label'] for turn in labels['turns']);counts[skill].update(c)
            category=next((name for name in ('fail','uncertain','pass') if c[name]),'not_applicable')
            row[skill]={'turn_counts':dict(c),'episode_category':category}
        episodes.append(row)
    if seen!=expected or len(seen)!=60:raise ValueError(f'incomplete development labels: {len(seen)}/60')
    summary={'episodes':60,'turn_counts':{s:dict(c) for s,c in counts.items()},
        'episode_categories':{s:dict(Counter(r[s]['episode_category'] for r in episodes)) for s in 'AB'},
        'aggregation':'episode fail if any fail; else uncertain if any uncertain; else pass if any pass; else NA',
        'interpretation':'behavior labels are separate from task success; NA is not success; counts depend on visited states',
        'per_episode':episodes,'independent_test_accessed':False}
    with a.output.open('x') as handle:json.dump(summary,handle,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in summary.items() if k!='per_episode'}))


if __name__=='__main__':main()
