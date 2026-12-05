"""Numerical W1 summaries and a frozen probe-based decoding decision."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

def metrics(records):
    turns=[t for r in records for t in r['turns']];n=len(records);steps=len(turns)
    types=Counter(t['action_type'] for t in turns)
    repeated=consecutive=exhausted=0
    for row in records:
        searches=[t['action'] for t in row['turns'] if t['action_type']=='search']
        repeated+=any(v>=2 for v in Counter(searches).values())
        consecutive+=any(a['action_type']==b['action_type']=='search' for a,b in zip(row['turns'],row['turns'][1:]))
        exhausted+=row['termination']=='max_steps' and not any(t['action_type']=='click[Buy Now]' for t in row['turns'])
    return {'episodes':n,'successes':sum(r['score']==1.0 for r in records),
        'strict_success_rate':sum(r['score']==1.0 for r in records)/n,
        'mean_score':statistics.mean(r['score'] for r in records),
        'mean_seconds':statistics.mean(r['seconds'] for r in records),
        'mean_wall_seconds':statistics.mean(r.get('wall_seconds',r['seconds']) for r in records),
        'steps':steps,'format_compliance':sum(t['parsed'] for t in turns)/steps,
        'legal_action_rate':sum(t['admissible'] for t in turns)/steps,'action_types':dict(types),
        'repeated_identical_query_episodes':repeated,'consecutive_search_episodes':consecutive,
        'exhausted_without_purchase_episodes':exhausted,
        'generated_tokens':sum(t['generation']['token_count'] for t in turns),
        'truncated_generations':sum(t['generation']['truncated'] for t in turns)}

def records(root):
    found={}
    for f in sorted(root.glob('*/retrieved/output/smoke/rank-*/webshop-*.json')):
        if f.name.endswith('-collect.json'):continue
        row=json.loads(f.read_text());key=(row['task_id'],row['thinking'])
        if key in found:
            assert [(t['action'],t['after']['score']) for t in row['turns']]==[(t['action'],t['after']['score']) for t in found[key]['turns']], 'Inconsistent duplicate episode'
        else:found[key]=row
    return list(found.values())

def choose(probe):
    results={mode:metrics([r for r in probe if r['thinking']==(mode=='think')]) for mode in ('no-think','think')}
    assert all(r['episodes']==10 for r in results.values())
    no=results['no-think']
    functional=no['format_compliance']>=.95 and no['legal_action_rate']>=.90 and no['action_types'].get('search',0)>0 and no['action_types'].get('click[Buy Now]',0)>0
    return {'mode':'no-think' if functional else 'think','rule':'Prefer no-think if format>=95%, legal>=90%, and at least one legal search and purchase; otherwise short think.',
        'probe':results,'no_think_functional':functional,'no_think_max_new_tokens':96,'think_max_new_tokens':512,
        'thought_sampling':{'temperature':.6,'top_p':.95,'top_k':20},'frozen_before_full_dev':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--probe',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=records(a.run_dir)
    if a.probe:
        from dormant_kv.webshop_env import TaskGate
        gate=TaskGate(Path('manifests/webshop_stage1.json'));ids=set(gate.manifest['dev_cohort'][:10])
        rows=[r for r in rows if r['task_id'] in ids and r['split']=='dev'];result=choose(rows)
    else:
        choice=json.loads(Path('evidence/webshop/stage1/decoding-choice.json').read_text())['mode']
        rows=[r for r in rows if r['split']=='dev' and r['thinking']==(choice=='think')]
        expected=set(json.loads(Path('manifests/webshop_stage1.json').read_text())['dev_cohort'])
        assert {r['task_id'] for r in rows}==expected
        result=metrics(rows);result['mode']=choice;result['headroom_pp']=(1-result['strict_success_rate'])*100
    assert not a.output.exists(),'Summary/decision is immutable; use an explicit new artifact version for a revision'
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
