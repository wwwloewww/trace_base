"""Python 3.12 train-only tau2 parent; existing CUDA child holds models once."""
import argparse,copy,importlib,json,os,select,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path


def now():return datetime.now(timezone.utc).isoformat()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);data=(json.dumps(value,ensure_ascii=False)+'\n').encode();path.write_bytes(data)
    for attempt in range(31):
        try:
            if path.read_bytes()==data:return
        except FileNotFoundError:pass
        time.sleep(1)
    raise OSError('Jindo report bytes not visible')


class Models:
    def __init__(self,worker,log):
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8')
        self.process=subprocess.Popen([os.environ['TAU2_GPU_PYTHON'],'-u',str(worker)],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=log.open('ab'),text=True,bufsize=1,env=env)
        self.generations=[];self.journal=log.with_name('model-generations.jsonl')
        ready=self.read(1800)
        if not ready.get('ready'):raise RuntimeError('CUDA model pair did not become ready: '+str(ready))
        self.ready=ready
    def read(self,timeout=1800):
        if not select.select([self.process.stdout],[],[],timeout)[0]:raise TimeoutError('Local model pipe did not return within 30 minutes')
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('CUDA child exited: '+str(self.process.poll()))
        return json.loads(line)
    def generate(self,role,messages,tools=None,thinking=False,maximum=1024,seed=17,model=None):
        request={'model':model or ('student'if role=='student'else'simulator'),'messages':messages,'tools':tools,
                 'thinking':thinking,'max_new_tokens':maximum,'seed':seed}
        self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush();reply=self.read()
        if 'error'in reply:raise RuntimeError('Local model: '+reply['error']+': '+reply['detail'])
        result={**reply['result'],'role':role};self.generations.append(result)
        with self.journal.open('a')as stream:stream.write(json.dumps({'request':request,'result':result},ensure_ascii=False)+'\n')
        return result
    def close(self):
        self.process.stdin.close()
        try:self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            # Only our own child is managed, never pre-existing services or holds.
            self.process.terminate();self.process.wait(timeout=60)


class LocalProvider:
    model='local/frozen-Qwen3-32B-no-think'
    def __init__(self,models,role):self.models,self.role=models,role
    def complete(self,request_id,messages,tools=None,**kwargs):
        from trace_base.tau2_local_protocol import parse_qwen_action
        r=self.models.generate(self.role,messages,tools,maximum=kwargs.get('max_tokens',1024))
        msg=parse_qwen_action(r['text'])
        if msg.get('tool_calls'):raise ValueError('User/judge emitted tools')
        return {'choices':[{'message':msg}]}


def ban_paid_apis():
    import litellm
    def forbidden(*args,**kwargs):raise RuntimeError('External model API forbidden in local tau2 probe')
    litellm.completion=forbidden;litellm.acompletion=forbidden


def episode(models,domain,task,thinking,identity,*,replay=None,trigger=None,hindsight=None,student_model='student'):
    from trace_base.native_bridge import NativeUser,native_messages,evaluate_native
    from trace_base.student_context import student_system_prompt
    from trace_base.tau2_local_protocol import parse_qwen_action,canonical_episode,fingerprint
    from tau2.data_model.message import ToolCall
    from tau2.data_model.simulation import SimulationRun,TerminationReason
    module=importlib.import_module('tau2.domains.'+domain+'.environment');env=module.get_environment()
    initial=task.initial_state;initial_history=[]if initial is None else(initial.message_history or [])
    if replay is None:env.set_state(initial.initialization_data if initial else None,initial.initialization_actions if initial else None,initial_history)
    messages=[{'role':'assistant','content':'Hi! How can I help you today?'}]
    if initial_history:
        from trace_base.native_bridge import openai_message
        messages=[openai_message(m)for m in initial_history]
        if not messages:raise ValueError('Empty initial history')
    from tau2.user.user_simulator_base import is_valid_user_history_message
    user_history=initial_history[:-1]if initial_history and initial_history[-1].role=='assistant'else initial_history
    user_history=[m for m in user_history if is_valid_user_history_message(m)]
    user=NativeUser(str(task.user_scenario),LocalProvider(models,'user'),identity,user_history)
    tools=[t.openai_schema for t in env.get_tools()];system=student_system_prompt(env.get_policy())
    turns=[];termination='max_steps';start=now();clock=time.monotonic();offset=len(models.generations)
    total_steps=0
    if replay is not None:
        cut=replay['turns'][trigger];messages=copy.deepcopy(cut['messages']);turns=copy.deepcopy(replay['turns'][:trigger])
        # Official strict state replay restores mutations without any generation.
        env.set_state(initial.initialization_data if initial else None,initial.initialization_actions if initial else None,native_messages(messages),strict=True)
        user.state=type(user.state).model_validate(cut['user_state']);user.turn=cut['user_turn'];total_steps=cut['total_steps']
    while total_steps<100:  # official default: user, agent and environment transitions each count
        if messages[-1]['role']=='assistant'and not messages[-1].get('tool_calls'):
            response,stopped=user.respond(messages[-1]);messages.append(response);total_steps+=1
            if stopped:
                termination='max_steps'if total_steps>=100 else'user_stop';break
        if total_steps>=100:break
        if sum(bool(m.get('benchmark_tool_error'))for m in messages)>=10:
            termination='too_many_errors';break
        turn=len(turns);snapshot={'messages':copy.deepcopy(messages),'user_state':user.state.model_dump(mode='json'),
             'user_turn':user.turn,'total_steps':total_steps,'turn':turn}
        wire=[{'role':'system','content':system}]+[{k:v for k,v in m.items()if k!='benchmark_tool_error'}for m in messages]
        if replay is not None and turn==trigger:
            wire.append({'role':'system','content':'Before this action, apply this correction based only on observed evidence: '+hindsight})
        r=models.generate('student',wire,tools,thinking=thinking,seed=17+turn,model=student_model)
        snapshot['generation']=r;turns.append(snapshot);total_steps+=1
        try:action=parse_qwen_action(r['text'],thinking)
        except (ValueError,KeyError,TypeError,json.JSONDecodeError)as error:
            termination='agent_error';snapshot['action_error']=str(error);break
        calls=action.get('tool_calls',[])
        for j,c in enumerate(calls):c['id']=f'call_{turn}_{j}'
        messages.append(action)
        # Official orchestrator completes a pending environment batch even when
        # the preceding assistant transition reaches the 100-step boundary.
        for c in calls:
            response=env.get_response(ToolCall(id=c['id'],name=c['function']['name'],arguments=json.loads(c['function']['arguments']),requestor='assistant'))
            messages.append({'role':'tool','tool_call_id':c['id'],'content':response.content,'benchmark_tool_error':response.error})
        if calls:total_steps+=1
        env.sync_tools()
        if sum(bool(m.get('benchmark_tool_error'))for m in messages)>=10:
            termination='too_many_errors';break
    end=now();simulation=SimulationRun(id=identity,task_id=task.id,seed=17,start_time=start,end_time=end,duration=time.monotonic()-clock,
        termination_reason=TerminationReason(termination),messages=native_messages(messages))
    evaluated=evaluate_native(task,simulation,LocalProvider(models,'judge'),identity,domain=domain)
    reward=evaluated['reward_info']['reward'];generations=copy.deepcopy(models.generations[offset:])
    canonical=canonical_episode(messages,generations,termination,reward)
    return {'task_id':task.id,'domain':domain,'role':'train','thinking':thinking,'student_model':student_model,
        'messages':messages,'turns':turns,'generations':generations,'termination':termination,'evaluation':evaluated,
        'reward':reward,'success':reward==1,'canonical_sha256':fingerprint(canonical),'canonical':canonical,
        'start_time':start,'end_time':end,'duration':time.monotonic()-clock,'paid_API_requests':0}


def judge_json(models,role,system,payload):
    from trace_base.tau2_local_protocol import parse_qwen_action
    r=models.generate(role,[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],maximum=4096)
    text=parse_qwen_action(r['text'])['content'].strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    return json.loads(text)


def quality(models,task,result):
    audit=judge_json(models,'simulator_audit',
        'Audit a local customer simulator. Scenario is the only private knowledge allowed to the user. '
        'User may learn facts from prior assistant speech, never unseen tool outputs. Check each USER reply for '
        'invented private facts, contradictions of scenario constraints, inappropriate early compromise/STOP, '
        'or impersonating tools/assistant. Do not confuse the assistant\'s errors with user errors. '
        'Return ONLY JSON {"hallucinated_overreach":boolean,"constraint_violation":boolean,"premature_stop":boolean,"reasoning":string}.',
        {'scenario':str(task.user_scenario),'messages':result['messages']})
    for key in ('hallucinated_overreach','constraint_violation','premature_stop'):
        if type(audit.get(key))is not bool:raise ValueError('Invalid simulator quality verdict')
    if not isinstance(audit.get('reasoning'),str)or not audit['reasoning'].strip():raise ValueError('Missing quality evidence')
    users=[m for m in result['messages']if m['role']=='user']
    valid=sum(isinstance(m.get('content'),str)and bool(m['content'].strip())and not m.get('tool_calls')and '<think>'not in m['content']and '<tool_call>'not in m['content']for m in users)
    return {'user_messages':len(users),'format_valid':valid,'audit':audit,
        'quality_passed':bool(users)and valid/len(users)>=.95 and not any(audit[k]for k in ('hallucinated_overreach','constraint_violation','premature_stop')),
        'method':'frozen local 32B greedy audit + programmatic format; not a human guarantee'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['determinism','probe'],required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=4);a=p.parse_args()
    root=a.root;os.environ['TAU2_DATA_DIR']=str(root/'data');os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
    sys.path[:0]=[str(root/'project/src'),str(root/'upstream/src')]
    from trace_base.tau2_local_protocol import fingerprint
    ban_paid_apis()
    from tau2.data_model.tasks import Task
    spec=json.loads(os.environ['TAU2_LOCAL_SPEC']);out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'train-scope.json').read_text());tasks={}
    for domain in ('retail','airline'):
        rows=json.loads((root/f'data/tau2/domains/{domain}/tasks.json').read_text())
        if {r['id']for r in rows}!=set(manifest['selected_train_ids'][domain]):raise ValueError('Train-only task projection differs')
        tasks[domain]={r['id']:Task.model_validate(r)for r in rows}
    # Models are constructed only after the physically train-only projection passes.
    models=Models(root/'project/scripts/modern_tau2_model_worker.py',out/'model-worker.log');records=[]
    try:
        if a.phase=='determinism':
            cases=manifest['selected_train_ids']['retail'][:10][a.shard::a.shards]
            for identity in cases:
                task=tasks['retail'][identity];pair=[]
                for repeat in range(2):
                    file=out/f'retail-{identity}-repeat{repeat}.json'
                    if file.exists():r=json.loads(file.read_text())
                    else:
                        r=episode(models,'retail',task,False,f'determinism-{identity}-repeat{repeat}');write(file,r)
                    pair.append(r)
                q=quality(models,task,pair[0]);write(out/f'retail-{identity}-quality.json',q)
                row={'task_id':identity,'canonical_equal':pair[0]['canonical_sha256']==pair[1]['canonical_sha256'],
                     'reward_equal':pair[0]['reward']==pair[1]['reward'],'rewards':[r['reward']for r in pair],'quality':q,
                     'trajectory_sha256':[fingerprint(r)for r in pair]};records.append(row)
                write(out/'progress.json',{'phase':a.phase,'records':records,'tasks_complete':len(records)})
                print(json.dumps({'task_id':identity,'repeat_pair_complete':True,'canonical_equal':row['canonical_equal'],'quality_passed':q['quality_passed']}),flush=True)
        else:
            gate=spec['determinism_gate']
            if not gate.get('passed')or gate.get('pairs')!=10 or gate.get('canonical_mismatches')!=0 or gate.get('reward_flips')!=0:
                raise PermissionError('Full ten-pair local simulator acceptance required before probe')
            jobs=[(domain,identity,thinking)for domain in ('retail','airline')
                  for identity in manifest['selected_train_ids'][domain]for thinking in (False,True)][a.shard::a.shards]
            root_records=[]
            def root_case(domain,identity,thinking,student_model):
                tag=f'{domain}-{identity}-think{int(thinking)}-{student_model}'
                file=out/(tag+'-root.json')
                if file.exists():r=json.loads(file.read_text())
                else:
                    r=episode(models,domain,tasks[domain][identity],thinking,tag,student_model=student_model);write(file,r)
                return r,tag
            def roots(student_model,label):
                cases=[]
                for domain,identity,thinking in jobs:
                    r,tag=root_case(domain,identity,thinking,student_model)
                    cases.append({'domain':domain,'task_id':identity,'thinking':thinking,'success':r['success'],'tag':tag})
                    write(out/'progress.json',{'phase':a.phase,'stage':label,'completed':len(cases),'total':len(jobs)})
                    print(json.dumps({'stage':label,'completed':len(cases),'total':len(jobs),'success':r['success']}),flush=True)
                write(out/(label+'.json'),{'source_package_sha256':spec['package']['sha256'],'cases':cases})
                return cases
            def barrier(label):
                deadline=time.monotonic()+21600
                while True:
                    parts=[]
                    for shard in range(a.shards):
                        try:r=json.loads((out.parent/f'shard{shard}'/(label+'.json')).read_text())
                        except (FileNotFoundError,json.JSONDecodeError):break
                        if r['source_package_sha256']!=spec['package']['sha256']:raise ValueError('Probe barrier source differs')
                        parts+=r['cases']
                    else:
                        if len(parts)!=70 or len({(r['domain'],r['task_id'],r['thinking'])for r in parts})!=70:raise ValueError('Root coverage differs')
                        return parts
                    if time.monotonic()>deadline:raise TimeoutError('Other train probe shards did not complete')
                    time.sleep(30)
            root_records=roots('student','roots-14b');all_roots=barrier('roots-14b')
            rates={str(mode):sum(r['success']for r in all_roots if r['thinking']==mode)/35 for mode in (False,True)}
            fallback=all(rate<.15 for rate in rates.values())
            if fallback:
                root_records=roots('simulator','roots-32b');all_roots=barrier('roots-32b');student_model='simulator'
            else:student_model='student'
            for item in root_records:
                domain,identity,thinking=item['domain'],item['task_id'],item['thinking'];task=tasks[domain][identity]
                parent=json.loads((out/(item['tag']+'-root.json')).read_text());corrections=[];last_trigger=-1
                if not parent['success']:
                    for depth in range(1,4):
                        if len(parent['turns'])<=last_trigger+1:break
                        proposal=judge_json(models,'reflection',
                            'You are a privileged train-only diagnostic teacher. Find the earliest still-incorrect STUDENT turn '
                            'strictly after min_turn. Use domain policy, tool evidence, user scenario and official train criteria '
                            'to identify an actual violation preventing final success. Return ONLY JSON '
                            '{"turn":integer,"hindsight":string,"evidence":string}, or {"turn":null,"hindsight":"","evidence":string} '
                            'if no grounded later repair exists. Hint must guide one next action and must not fabricate observations. '
                            'No dev/test data are available.',
                            {'min_turn':last_trigger,'policy':importlib.import_module('tau2.domains.'+domain+'.environment').get_environment().get_policy(),
                             'scenario':str(task.user_scenario),'official_train_criteria':task.evaluation_criteria.model_dump(mode='json')if task.evaluation_criteria else None,
                             'failure_reward':parent['evaluation'],'messages':parent['messages'],
                             'student_turns':[{'turn':t['turn'],'before':t['messages'],'generation':t['generation']['text']}for t in parent['turns']]})
                        trigger=proposal.get('turn')
                        if trigger is None:break
                        if type(trigger)is not int or not last_trigger<trigger<len(parent['turns']) or not isinstance(proposal.get('hindsight'),str)or not proposal['hindsight'].strip():
                            raise ValueError('Invalid grounded relay trigger')
                        next_file=out/(item['tag']+f'-relay{depth}.json')
                        if next_file.exists():child=json.loads(next_file.read_text())
                        else:
                            child=episode(models,domain,task,thinking,item['tag']+f'-relay{depth}',replay=parent,trigger=trigger,
                                hindsight=proposal['hindsight'],student_model=student_model)
                            child['correction']=proposal;child['parent_canonical_sha256']=parent['canonical_sha256'];write(next_file,child)
                        corrections.append({'depth':depth,'turn':trigger,'strict_final_success':child['success']})
                        last_trigger=trigger;parent=child
                        if child['success']:break
                row={**item,'student_model':student_model,'strict_flip':not item['success']and parent['success'],'corrections':corrections,
                    'final_reward':parent['reward'],'final_canonical_sha256':parent['canonical_sha256']};records.append(row)
                write(out/'progress.json',{'phase':a.phase,'stage':'relay','completed':len(records),'total':len(root_records)})
                print(json.dumps({'stage':'relay','completed':len(records),'strict_flip':row['strict_flip']}),flush=True)
            write(out/'model-selection.json',{'14b_mode_rates':rates,'fallback_32b':fallback,'all_selected_root_cases':all_roots})
        report={'passed':True,'phase':a.phase,'shard':a.shard,'shards':a.shards,'records':records,
            'models':models.ready,'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'independent_test_manifest_opened':False}
        write(out/'completed.json',report)
    finally:models.close()

if __name__=='__main__':main()
