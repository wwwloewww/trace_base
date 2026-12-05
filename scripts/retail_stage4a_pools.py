"""Train-only hindsight corrections, deterministic tool replay and normal-step anchors."""
import copy
import hashlib
import json
from pathlib import Path
import time
from trace_base.storage import canonical,digest
from trace_base.retail import Retail
from trace_base.episodes import run_student_episode
from trace_base.providers import ProviderError
from label_d5_turns import PROMPT as LABEL_PROMPT,validate as validate_labels
from prepare_d5_probe_judgments import PROMPT as REPAIR_PROMPT

ROOT=Path('runs/retail/stage4a_32b')
TEACHER_PROTOCOL='postfix_rules_no_meta_v2'
def teacher_guidance(skills,hindsight):
    rules='\n\n'.join(Path(f'manifests/diag_d5/skill_{skill.lower()}.md').read_text() for skill in skills)
    return rules+'\n\nCorrection guidance for this decision: '+hindsight+'\n\nReason naturally using only conversation and tool evidence. In your <think> reasoning, never mention hindsight, hints, rules, packages, correction guidance, or privileged instructions. Produce the corrected next action in the usual format.'

def action_key(message):
    return canonical({'content':message.get('content') or '','tool_calls':[
        {'name':c['function']['name'],'arguments':json.loads(c['function']['arguments']) if isinstance(c['function']['arguments'],str) else c['function']['arguments']}
        for c in message.get('tool_calls',[])]})

def json_reply(provider,request_id,messages):
    error=None
    for attempt in range(3):
        response=provider.complete(request_id+f':a{attempt}',messages,response_format={'type':'json_object'},max_tokens=4096)
        try:
            text=response['choices'][0]['message']['content'].strip()
            if text.startswith('~~~') or text.startswith(chr(96)*3):text='\n'.join(text.splitlines()[1:-1])
            return json.loads(text),response.get('usage',{})
        except (ValueError,KeyError,TypeError) as exc:error=exc
    raise ValueError('structured judgment invalid after bounded retries') from error

def label_report(report,provider):
    episode=report['episode'];eid=report['trajectory']['trajectory_id']
    folder=ROOT/'labels'/eid;folder.mkdir(parents=True,exist_ok=True);path=folder/'labels.json'
    messages=episode['messages']
    indices=[i for i,m in enumerate(messages) if m['role']=='assistant' and any(x['role']=='user' for x in messages[:i])]
    if path.exists():return validate_labels(json.loads(path.read_text()),indices,messages)
    prompt=LABEL_PROMPT+'\nExact behavior requirements:\nA:\n'+Path('manifests/diag_d5/skill_a.md').read_text()+'\nB:\n'+Path('manifests/diag_d5/skill_b.md').read_text()
    payload={'policy':episode['student_system'],'requested_message_indices':indices,
             'transcript':[{'index':i,**{k:v for k,v in m.items() if k in ('role','content','tool_calls','tool_call_id','benchmark_tool_error')}} for i,m in enumerate(messages)]}
    request=[{'role':'system','content':prompt},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
    for semantic_attempt in range(3):
        data,usage=json_reply(provider,eid+f':labels:validation{semantic_attempt}',request)
        try:validate_labels(data,indices,messages)
        except (ValueError,KeyError,TypeError) as exc:
            (folder/f'rejected-{time.time_ns()}.json').write_text(json.dumps({'data':data,'error':str(exc),'usage':usage},ensure_ascii=False)+'\n')
            if semantic_attempt==2:raise
            request=request[:2]+[{'role':'assistant','content':json.dumps(data,ensure_ascii=False)},
                {'role':'user','content':'The previous labels failed validation: '+str(exc)+'. Re-evaluate every requested decision using only evidence up to that decision and its immediately following tool results. Do not merely remove future citations while retaining claims learned from later dialogue. Return the complete corrected JSON with all requested indices.'}]
            continue
        break
    data.update(episode_id=eid,task_id=episode['task_id'],split=episode['split'],usage=usage,model=provider.model)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    return data

def replay(adapter,report,index):
    episode=report['episode'];adapter.reset(episode['task_id'],report['trajectory']['seed'],split='train_demo')
    observed={}
    for message in episode['messages'][:index]:
        for call in message.get('tool_calls',[]):
            observed[call['id']]=adapter.step(call['id'],call['function']['name'],json.loads(call['function']['arguments']))
        if message['role']=='tool':
            actual=observed[message['tool_call_id']]
            assert actual['content']==message['content'] and actual['benchmark_tool_error']==message.get('benchmark_tool_error',False)
    return adapter

def collect_report(report,student,simulator,judge,store,labels):
    ep=report['episode'];trajectory=report['trajectory'];assert ep['split']=='train_demo'
    task,seed=ep['task_id'],trajectory['seed'];eid=trajectory['trajectory_id']
    out=ROOT/'pool-candidates'/eid;out.mkdir(parents=True,exist_ok=True)
    positions=sorted(r['message_index'] for r in labels['turns'])
    assert len(report['turn_traces'])==len(positions),'every assistant decision must have its own original prefix'
    traces=dict(zip(positions,report['turn_traces'],strict=True))
    candidates=[]
    for row in labels['turns']:
        index=row['message_index'];trace=traces[index]
        prompt={'messages':trace['student_messages'],'tools':trace['tools']}
        prefix=canonical(prompt);key=hashlib.sha256(prefix.encode()).hexdigest()
        safe=all(row[k]['label'] in ('pass','not_applicable') for k in ('A','B'))
        if trajectory['benchmark_score']==1 and safe:
            m=ep['messages'][index]
            if all(not x.get('benchmark_tool_error') for x in ep['messages'][index+1:index+1+len(m.get('tool_calls',[]))]):
                item={'task_id':task,'seed':seed,'split':'train_demo','prefix_sha256':key,
                    'student_prompt':prefix,'teacher_prompt':prefix,'student_messages':trace['student_messages'],
                    'teacher_messages':trace['student_messages'],'tools':trace['tools'],'action':m,
                    'action_type':'tool:'+','.join(c['function']['name'] for c in m.get('tool_calls',[])) if m.get('tool_calls') else 'speech',
                    'full_generation':trace['response'].get('local_generation'),'labels':row,'source_episode':eid}
                (out/f'anchor-m{index}.json').write_text(json.dumps(item,ensure_ascii=False)+'\n')
        if trajectory['benchmark_score']==0:
            failures=[k for k in ('A','B') if row[k]['label']=='fail']
            if failures:candidates.append((index,row,trace,prefix,key,failures))
    candidates.sort(key=lambda x:x[0])
    terminal_checks=0
    for ordinal,(index,label,trace,prefix,prefix_hash,skills) in enumerate(candidates):
        target=out/f'correction-v2-m{index}.json'
        if target.exists():
            terminal_checks+=int('branch_termination' in json.loads(target.read_text()))
            continue
        hindsight='\n'.join(label[k]['hindsight'] for k in skills)
        guidance=teacher_guidance(skills,hindsight)
        teacher_messages=copy.deepcopy(trace['student_messages'])+[{'role':'system','content':guidance}]
        request_id=f'stage4a-correction-v2-{ordinal}-t{task}-s{seed}:agent:0'
        try:generated=student.complete(request_id,teacher_messages,trace['tools'])
        except ValueError as exc:
            target.write_text(json.dumps({'task_id':task,'seed':seed,'split':'train_demo','source_episode':eid,
                'message_index':index,'teacher_protocol':TEACHER_PROTOCOL,'status':'generation_invalid',
                'prefix_sha256':prefix_hash,'skills':skills,'error':str(exc)},ensure_ascii=False)+'\n')
            continue
        corrected=generated['choices'][0]['message']
        record={'task_id':task,'seed':seed,'split':'train_demo','source_episode':eid,'message_index':index,'teacher_protocol':TEACHER_PROTOCOL,
                'prefix_sha256':prefix_hash,'student_prompt':prefix,'student_messages':trace['student_messages'],
                'teacher_prompt':canonical({'messages':teacher_messages,'tools':trace['tools']}),
                'teacher_messages':teacher_messages,'tools':trace['tools'],'hindsight':hindsight,'skills':skills,
                'original_action':ep['messages'][index],'corrected_action':corrected,'full_generation':generated.get('local_generation')}
        if action_key(corrected)==action_key(record['original_action']):
            record['status']='unchanged';target.write_text(json.dumps(record,ensure_ascii=False)+'\n');continue
        adapter=replay(Retail('work/upstream/tau2-bench','manifests/retail_v1.json'),report,index)
        results=[]
        try:
            for i,call in enumerate(corrected.get('tool_calls',[])):
                results.append(adapter.step(f'correction-{eid}-{index}-{i}',call['function']['name'],json.loads(call['function']['arguments'])))
        except (ValueError,KeyError,TypeError) as exc:
            record.update(status='tool_invalid',error_type=type(exc).__name__);target.write_text(json.dumps(record,ensure_ascii=False)+'\n');continue
        payload={'policy':ep['student_system'],'skill':skills,'target_failure':label,
                 'conversation_prefix':ep['messages'][:index],'original_action':record['original_action'],
                 'new_full_reasoning_and_action':generated.get('local_generation',{}).get('full_generated_text',''),
                 'new_parsed_action':corrected,'new_tool_results':results}
        verdict,usage=json_reply(judge,eid+f':repair-m{index}',[
            {'role':'system','content':REPAIR_PROMPT},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}])
        assert all(type(verdict[k]) is bool for k in ('correction_effective','action_valid','meta_leak','uncertain'))
        record.update(judgment=verdict,judge_usage=usage,following_tool_results=results)
        approved=verdict['correction_effective'] and verdict['action_valid'] and not verdict['meta_leak'] and not verdict['uncertain']
        record['status']='single_step_verified' if approved else 'rejected_by_judge'
        # Prioritize a complete terminal check for the first two approved error locations in each failed root.
        if approved and terminal_checks<2:
            terminal_checks+=1
            branch_id=f'stage4a-branch-v2-m{index}-t{task}-s{seed}'
            scripted=[ep['messages'][i] for i in positions if i<index]
            assistant_count=[0];user_count=[0]
            cached_users=[m for m in ep['messages'][:index] if m['role']=='user']
            class BranchStudent:
                model=student.model;mock=False;supports_attempt_limits=True
                identity={'source':student.identity,'hindsight_applied_once':True,'source_prefix_sha256':prefix_hash}
                def complete(self,request_id,messages,tools=None,**settings):
                    count=assistant_count[0];assistant_count[0]+=1
                    if count<len(scripted):return {'choices':[{'message':scripted[count],'finish_reason':'stop'}],'model':self.model}
                    if count==len(scripted):return generated
                    return student.complete(request_id,messages,tools,**settings)
            class BranchUser:
                model=simulator.model;mock=False;supports_attempt_limits=True
                def complete(self,request_id,messages,tools=None,**settings):
                    count=user_count[0];user_count[0]+=1
                    if count<len(cached_users):return {'choices':[{'message':cached_users[count],'finish_reason':'stop'}],'model':self.model}
                    return simulator.complete(request_id,messages,tools,**settings)
            branch=run_student_episode(Retail('work/upstream/tau2-bench','manifests/retail_v1.json'),
                BranchStudent(),BranchUser(),judge,store,branch_id,task,seed,split='train_demo',onpolicy_training=True,
                max_agent_calls=40,max_total_calls=80,max_seconds=3600)
            branch_path=out/f'branch-v2-m{index}.json';branch_path.write_text(json.dumps(branch,ensure_ascii=False,indent=2)+'\n')
            record['terminal_reward']=branch['evaluation']['reward'] if branch['evaluation'] and isinstance(branch['evaluation'].get('reward'),(int,float)) else None
            if record['terminal_reward'] is None and branch['evaluation']:
                record['terminal_reward']=branch['evaluation'].get('reward_info',{}).get('reward')
            record['branch_evaluation']=branch['evaluation'];record['branch_termination']=branch['termination']
            if record['terminal_reward']==1:record['status']='terminal_flip_verified'
        target.write_text(json.dumps(record,ensure_ascii=False)+'\n')
    (out/'v2-completed.json').write_text(json.dumps({'episode_id':eid,'teacher_protocol':TEACHER_PROTOCOL,'candidate_count':len(candidates)})+'\n')
