"""Summarize accepted D5 skill labels, explicitly distinguish partial coverage."""
import collections
import json
from pathlib import Path


def main():
    root=Path('runs/diag-d5/skill-labels-v1')
    candidates=[json.loads(x) for x in Path('runs/diag-d5/turn-data-v1/turn_candidates.jsonl').read_text().splitlines()]
    expected=collections.defaultdict(set)
    for row in candidates:expected[row['source']].add(row['message_index'])
    counts={s:collections.Counter() for s in ('A','B')};seen=set();turns=0
    for p in root.glob('*/labels.json'):
        d=json.loads(p.read_text());source=d['source']
        if source not in expected or source in seen:raise ValueError('unexpected or duplicate source')
        actual=[r['message_index'] for r in d['turns']]
        if len(actual)!=len(set(actual)) or set(actual)!=expected[source]:raise ValueError('incomplete turn coverage')
        seen.add(source)
        for row in d['turns']:
            turns+=1
            for skill in counts:counts[skill][row[skill]['label']]+=1
    report={'complete':set(expected)==seen,'episodes':len(seen),'expected_episodes':len(expected),
            'turns':turns,'expected_turns':len(candidates),'skills':{k:dict(v) for k,v in counts.items()},
            'missing_sources':sorted(set(expected)-seen)}
    (root/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='missing_sources'}))

if __name__=='__main__':main()
