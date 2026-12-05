"""Offline development-only D0 audit. Never loads test tasks or calls models."""
import collections
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = dict(qwen4='validation-qwen4-highest-cspd-v1', qwen38='validation-qwen38-highest-cspd-v1', deepseek='validation-qwen-kimi-cspd-native-v1', kimi='validation-kimi-cspd-ppu-complete-v1')

def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'))

def load_reports(folder):
    result = {}
    for path in sorted((ROOT/'runs'/folder).glob('val-*.json')):
        d = json.loads(path.read_text()); t = d['trajectory']
        if t['split'] != 'validation':
            raise ValueError('Only development trajectories allowed')
        arm = 'prompt' if t['producer_identity']['use_prompt'] else 'bare'
        key = (str(t['task_id']), t['seed'], arm)
        if key in result:
            raise ValueError(f'duplicate trajectory: {key}')
        result[key] = (path, d)
    return result

def first_turns(d):
    messages = d['trajectory']['messages']
    ui = next((i for i,m in enumerate(messages) if m['role']=='user'), None)
    if ui is None:return None,None
    a = next((m for m in messages[ui+1:] if m['role']=='assistant'), None)
    if a is not None:
        calls=[]
        for c in a.get('tool_calls',[]):
            f=c['function']; args=f['arguments']
            try:args=json.loads(args) if isinstance(args,str) else args
            except ValueError:pass
            calls.append({'name':f['name'],'arguments':args})
        a={'content':a.get('content'),'tool_calls':calls}
    return canonical(messages[ui].get('content')), canonical(a) if a is not None else None

def features(d):
    e=d['episode'];t=d['trajectory'];messages=t['messages'];observed='';calls={};prev_failed=None;evidence=collections.defaultdict(list);actual=[]
    for i,m in enumerate(messages):
        if m['role']=='assistant':
            for c in m.get('tool_calls',[]):
                f=c['function'];args=f['arguments']
                try:args=json.loads(args) if isinstance(args,str) else args
                except ValueError:args={};evidence['parse_or_format_error'].append(i)
                sig=canonical([f['name'],args]);calls[c['id']]=(sig,i);actual.append((f['name'],args))
                for k,v in args.items():
                    if k in {'order_id','product_id','item_id','item_ids','new_item_ids','payment_method_id'}:
                        for item in (v if isinstance(v,list) else [v]):
                            # #W normalization is legitimate; never treat the model's own guesses as evidence.
                            token=str(item).lstrip('#')
                            if token and token not in observed:
                                evidence['hallucinated_id_or_arg_candidate'].append({'message':i,'argument':k,'value':item})
        elif m['role']=='tool':
            sig,ai=calls.get(m.get('tool_call_id'),(None,None))
            if m.get('benchmark_tool_error') is True:
                if sig is not None and sig==prev_failed:evidence['repeated_failed_tool_loop'].append({'message':i,'call_message':ai})
                prev_failed=sig
            else:prev_failed=None
            observed+='\n'+str(m.get('content',''))
        elif m['role']=='user':observed+='\n'+str(m.get('content',''))
    errors=canonical(e.get('errors',[])+t.get('validation_errors',[]))
    if any(x in errors.lower() for x in ('parse','format','empty','<think>','truncat','mixed','json','agent_error')):
        evidence['parse_or_format_error'].append({'errors':e.get('errors',[]),'validation_errors':t.get('validation_errors',[])})
    reward=e.get('evaluation',{}).get('reward_info',{}) or {}
    for check in reward.get('action_checks',[]) or []:
        if check.get('tool_type')=='write' and check.get('action_match') is False:
            name=check['action']['name'];same=[a for n,a in actual if n==name]
            # An unmatched expected write is not enough to prove an executed write's args were wrong.
            label='unmatched_write_args_candidate' if same else 'missing_write_mutation'
            evidence[label].append({'expected_action_id':check['action'].get('action_id'),'tool':name})
    if (reward.get('db_check') or {}).get('db_match') is True and t['benchmark_score']==0:
        nl=reward.get('nl_assertions') or [];other=[a for a in reward.get('action_checks',[]) or [] if a.get('action_match') is False]
        env=[a for a in reward.get('env_assertions',[]) or [] if a.get('met') is False]
        if any(a.get('met') is False for a in nl) and not other and not env:
            evidence['communication_or_nl_assertion_only'].append(True)
        else:evidence['db_match_but_other_evaluation_failure'].append(True)
    return dict(evidence)

def main():
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    data={r:load_reports(p) for r,p in V1.items()};common=set.intersection(*(set(k[:2] for k in v if k[2]=='bare') for v in data.values()))
    pairwise={};matrix=[]
    for a,b in itertools.combinations(data,2):
        counts=collections.Counter()
        for task,seed in sorted(common):
            da=data[a][task,seed,'bare'][1];db=data[b][task,seed,'bare'][1];ua,aa=first_turns(da);ub,ab=first_turns(db)
            counts['pairs']+=1
            if ua is not None and ua==ub:
                counts['first_user_identical']+=1
                if aa is not None and ab is not None:
                    counts['both_first_actions_present']+=1;counts['first_action_identical_given_same_user']+=int(aa==ab)
            counts['score_disagreement']+=int(da['trajectory']['benchmark_score']!=db['trajectory']['benchmark_score'])

        for key in ('first_user_identical','both_first_actions_present','first_action_identical_given_same_user','score_disagreement'): counts.setdefault(key,0)
        pairwise[a+'__'+b]=dict(counts)
    all_user_same=0
    for task,seed in sorted(common):
        row={'task_id':task,'seed':seed,'routes':{}};users=[]
        for r,v in data.items():
            p,d=v[task,seed,'bare'];u,a=first_turns(d);users.append(u)
            row['routes'][r]={'score':d['trajectory']['benchmark_score'],'first_user_sha256':hashlib.sha256((u or '').encode()).hexdigest(),'first_action_sha256':hashlib.sha256((a or '').encode()).hexdigest(),'source':str(p.relative_to(ROOT))}
        row['first_user_all_identical']=None not in users and len(set(users))==1;all_user_same+=row['first_user_all_identical'];matrix.append(row)
    metadata={}
    for r,v in data.items():
        bare=[d for (_,_,arm),(p,d) in v.items() if arm=='bare'];terms=collections.Counter(d['episode']['termination'] for d in bare);judges=collections.Counter(d['episode']['identity'].get('judge') for d in bare)
        failures=[d for d in bare if d['trajectory']['benchmark_score']==0]
        metadata[r]={'bare_count':len(bare),'bare_successes':sum(d['trajectory']['benchmark_score'] or 0 for d in bare),'terminations':dict(terms),'judge_models':dict(judges),'failed_count':len(failures),'failures_with_agent_error':sum(d['episode'].get('termination') == 'agent_error' for d in failures)}
    report={'scope':'D0-1 offline development comparison','common_pairs':len(common),'first_user_all_identical':all_user_same,'pairwise':pairwise,'routes':metadata,'task_seed_matrix':matrix,'limitations':['Different first-user text proves input divergence, not simulator-thinking causality.','Same user text is not proof of identical full model input/runtime; GPU causal attribution requires controlled D1.','Tool call IDs removed and JSON args normalized in action comparisons.']}
    (out/'diag_d0_bare_variance_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    attribution={}
    for version,sets in [('v1',data),('v2',{r:load_reports(f'validation-{r}-dev-r2-cspd-v1') for r in data})]:
        for r,v in sets.items():
            records=[];counts=collections.Counter();n=0
            for task,seed in sorted({k[:2] for k in v}):
                if not all((task,seed,arm) in v for arm in ['bare','prompt']):continue
                b=v[task,seed,'bare'][1]['trajectory']['benchmark_score'];c=v[task,seed,'prompt'][1]['trajectory']['benchmark_score']
                if b is None or c is None:continue
                n+=1
                if b==c:continue
                direction='regression' if b>c else 'improvement';arm='prompt' if b>c else 'bare';path,d=v[task,seed,arm];f=features(d);counts[direction]+=1
                for label in f:counts[direction+':'+label]+=1
                records.append({'task_id':task,'seed':seed,'direction':direction,'analyzed_failed_arm':arm,'source':str(path.relative_to(ROOT)),'features':f})
            attribution[version+':'+r]={'complete_pairs':n,'counts':dict(counts),'discordant_pairs':records}
    (out/'diag_d0_pair_error_attribution.json').write_text(json.dumps({'scope':'D0-2 descriptive multi-label evidence, not causal attribution','limitations':['Novel IDs and mismatched write arguments are candidates for review, not proven hallucination or wrong intent.','Features overlap; totals do not sum to failure count.','Only persisted development evaluation checks used; no independent test accessed.'],'routes':attribution},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'common_bare_pairs':len(common),'identical_first_user_all_four':all_user_same,'pairwise':pairwise,'routes':metadata},ensure_ascii=False))

if __name__=='__main__':main()
