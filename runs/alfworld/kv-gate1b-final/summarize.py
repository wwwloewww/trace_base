"""Score the step-zero control and the eligible single-family modules without opening sealed splits."""
import argparse
import json
from pathlib import Path
import sys

from dormant_kv.alfworld_env import list_games
from trace_base.evaluation import diagnostic_binary_summary

sys.path.insert(0,str(Path('scripts').resolve()))
from summarize_alfworld_baseline import group_metrics
from summarize_alfworld_checkpoint import FAMILIES, read_results

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--init-only',action='store_true')
parser.add_argument('--families',nargs='+',choices=FAMILIES)
args=parser.parse_args()
root=Path(__file__).parent
runs=root.parent
data=Path('work/alfworld-assets/json_2.1.1')
expected={g.task_id:g.family for g in list_games(data,'valid_seen') if g.family in FAMILIES}
assert len(expected)==92
runtime='2.10.0+rocm7.2.0.gitb6ee5fde 7.2.26015 5.2.0'

def verify_archive(folder, count):
    paths=list(folder.glob('w*/retrieved/output/runtime-version.txt'))
    assert len(paths)==count and all(p.read_text().strip()==runtime for p in paths),folder
    if folder.parent!=root:
        return
    receipts=list(folder.glob('w*/receipt.json'))
    assert len(receipts)==count
    for receipt in receipts:
        parent=receipt.parent
        state=json.loads((parent/'status.json').read_text())
        archive=json.loads((parent/'retrieved/output/bootstrap-status.json').read_text())
        plan=json.loads((parent/'plan.json').read_text())
        assert state['stage']=='finished' and state['exit_code']==archive['exit_code']==0
        assert state['attempt_id']==archive['attempt_id']
        assert plan['dependencies_sha256']=='e5bb47db833f5eff6c8c11031ded7e49a97728460374124face7cb583c9b4548'


def load(folder, games, adapter_key, families=FAMILIES):
    count={'eval-clean':13,'eval-heat':8,'eval-cool':13,'eval-picktwo':12}.get(folder.name,46)
    verify_archive(folder,count)
    return read_results(folder,games,families=families,adapter_key=adapter_key)


def compare(ref, candidate, tasks):
    tasks=sorted(tasks)
    def scores(items):
        return [{'task_id':task,'episode_seed':items[task]['seed'],'score':int(items[task]['success'])} for task in tasks]
    for task in tasks:
        assert ref[task]['turns'][0]['state']==candidate[task]['turns'][0]['state'],task
    paired=diagnostic_binary_summary(scores(ref),scores(candidate),tasks,[101],resamples=20_000)
    paired={key:value for key,value in paired.items() if not key.startswith('replicate_')}
    return {'reference':group_metrics([ref[t] for t in tasks]),
            'candidate':group_metrics([candidate[t] for t in tasks]),'paired':paired}

bare,id_bare=load(runs/'bare-gate1-v1',expected,'lora_sha256')
lora,id_lora=load(runs/'lora-step8-gate1a-v2',expected,'lora_sha256')
pooled,id_pooled=load(runs/'kv-eval-gate1b-v2b',expected,'kv_sha256')
init,id_init=load(root/'eval-init',expected,'kv_sha256')
assert all(identity[:3]==id_bare[:3] for identity in (id_lora,id_pooled,id_init)) and id_bare[2]==101
assert id_pooled[3]=='f20d1b9c9664e28246a55c306d39327d54a2b591504d39303be5df3393fa6f8e'
assert id_init[3]==json.loads((root/'eval-init/kv-asset.json').read_text())['sha256']
assert [sum(r['success'] for r in group.values()) for group in (bare,lora,pooled)]==[13,29,32]
by_family={family:{task:kind for task,kind in expected.items() if kind==family} for family in FAMILIES}
main={'identity':{'model_revision':id_bare[0],'data_zip_sha256':id_bare[1],'seed':id_bare[2],
                  'lora_sha256':id_lora[3],'pooled_sha256':id_pooled[3],'init_sha256':id_init[3]},
      'initialization_control':{key:{'init_vs_bare':compare(bare,init,tasks),
                                     'pooled_vs_init':compare(init,pooled,tasks)}
                                for key,tasks in [('overall',expected),*by_family.items()]}}
if not args.init_only:
    main['independent_modules']={}
    combined={}
    for name,games in by_family.items():
        if args.families and name not in args.families:
            continue
        gate=json.loads((root/f'train-{name.lower()}/gate.json').read_text())
        module={'training_gate':gate}
        if gate['passed']:
            candidate,identity=load(root/f'eval-{name.lower()}',games,'kv_sha256',[name])
            assert identity[:3]==id_bare[:3] and identity[3]==gate['checkpoints']['16']
            combined.update(candidate)
            module['comparisons']={label:compare(source,candidate,games)
                                   for label,source in [('bare',bare),('init',init),('lora',lora),('pooled',pooled)]}
        else:
            assert not list((root/f'eval-{name.lower()}').glob('w*/receipt.json'))
        main['independent_modules'][name]=module
    if combined.keys()==expected.keys():
        main['family_routed_aggregate']={label:compare(source,combined,expected)
                                         for label,source in [('bare',bare),('init',init),('lora',lora),('pooled',pooled)]}
out=root/('init-paired-summary.json' if args.init_only else
          'partial-paired-summary.json' if args.families else 'paired-summary.json')
out.write_text(json.dumps(main,indent=2)+'\n')

def concise(comparison):
    p=comparison['paired']; s=comparison['candidate']
    return s['successes'], p['episodes'], p['wins'],p['losses'],p['delta'],p['paired_task_ci95'],p['mcnemar_exact_two_sided_p'],s['valid_actions'],s['turns']

for family, outcome in main['initialization_control'].items():
    print(family,{label:concise(x) for label,x in outcome.items()})
for family,module in main.get('independent_modules',{}).items():
    print(family,{label:concise(x) for label,x in module.get('comparisons',{}).items()} or module['training_gate'])
