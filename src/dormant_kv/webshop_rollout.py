"""WebShop inference and LEAFE-style breadth-first counterfactual collection."""
from __future__ import annotations
from collections import deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import time

from .baseline import QwenPolicy
from .counterfactual import Branch,REFLECTION
from .webshop_env import WebShopEpisode,WebShopState,canonical,parse_action,legal_action,action_type
from .webshop_prompts import WEBSHOP_TEMPLATE, WEBSHOP_TEMPLATE_NO_HIS
from .generation import generation_inputs,generate_with_cache

def make_prompt(goal,state,history,*,thinking=False):
    recent=history[-2:]
    values=dict(task_description=goal,current_observation=state.observation,
        available_actions='\n'.join(f"'{a}'," for a in state.actions))
    text=WEBSHOP_TEMPLATE_NO_HIS.format(**values)
    if recent:
        records='\n'.join(f"[Observation {i+1}: '{s.observation}', Action {i+1}: '{a}']" for i,(s,a) in enumerate(history) if i>=len(history)-2)
        candidate=WEBSHOP_TEMPLATE.format(**values,step_count=len(history),history_length=len(recent),
            action_history=records,current_step=len(history)+1)
        if len(candidate)<=13000:text=candidate
    if not thinking:
        text=text.split('You should first reason step-by-step')[0]+(
            'Choose exactly one admissible action and return only <action>search[your query]</action> '
            'or <action>click[button]</action>, with no extra text.\n')
    return text

class WebShopPolicy(QwenPolicy):
    def __init__(self,model_dir,*,max_think_tokens=512):
        from trace_base.rocm_sdpa import enable_explicit_kv_repeat
        enable_explicit_kv_repeat()
        super().__init__(model_dir,max_think_tokens=max_think_tokens)
        self.model.requires_grad_(False)
    def generate(self,prompt,thinking,seed,*,rollout_sample=False,reflection=False):
        torch=self.torch;ids=self.encode(prompt,thinking)
        limit=512 if reflection or thinking else 96
        kwargs={'max_new_tokens':limit,'do_sample':bool(thinking or rollout_sample or reflection)}
        if kwargs['do_sample']:kwargs.update(temperature=.7 if rollout_sample or reflection else .6,top_p=.95,top_k=0 if rollout_sample or reflection else 20)
        from torch.nn.attention import sdpa_kernel,SDPBackend
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            torch.manual_seed(seed);output=generate_with_cache(self.model,**generation_inputs(self,ids),**kwargs)
        tokens=output[0,ids.input_ids.shape[-1]:].tolist()
        return {'text':self.tokenizer.decode(tokens,skip_special_tokens=False),'token_ids':tokens,
            'token_count':len(tokens),'truncated':len(tokens)==limit,'seconds':time.monotonic()-start,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'settings':kwargs}

def state_from_record(record):
    return WebShopState(**{**record,'actions':tuple(record['actions']),'clickables':tuple(record['clickables'])})

def prefix_digest(history,current):
    value={'history':[(s.sha256,a) for s,a in history],'current':current.sha256}
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def run_episode(episode,policy,thinking,seed,*,prefix=None,reflection='',sample=False):
    history=list(prefix or []);episode.replay(history);turns=[];start=time.monotonic()
    for step in range(len(history),episode.max_steps):
        state=episode.current
        if state.done:break
        bare=make_prompt(episode.goal,state,history,thinking=thinking)
        injected=bool(reflection) and not turns
        prompt=bare+f'\nExperience from the previous attempt:\n{reflection}\nUse the evidence to try a corrected action.' if injected else bare
        generated=policy.generate(prompt,thinking,seed+step*17,rollout_sample=sample)
        action=parse_action(generated['text'],thinking=thinking);legal=legal_action(action,state)
        after=episode.step(action)
        turns.append({'step':step+1,'state':asdict(state),'student_prompt':bare,'generation_prompt':prompt,
            # The model sees its prompt (last two turns), not the full hidden replay history.
            'prefix_sha256':hashlib.sha256(bare.encode()).hexdigest(),
            'history_sha256':prefix_digest(history,state),
            'reflection_injected':injected,'action':action,'parsed':action is not None,'admissible':legal,
            'action_type':action_type(action) if legal else ('unparsed' if action is None else 'illegal'),
            'generation':generated,'after':asdict(after)})
        history.append((state,action))
        if after.done:break
    return {'task_id':episode.identifier,'split':episode.split,'seed':seed,'goal':episode.goal,'thinking':thinking,
        'score':episode.score,'success':episode.score==1.0,'done':episode.done,
        'termination':'purchase' if episode.done else 'max_steps','seconds':time.monotonic()-start,
        'turns':turns,'replayed_steps':len(prefix or [])}

def propose_rewinds(trajectory,goal,policy,seed):
    for j,end in enumerate(list(range(5,len(trajectory),5))+[len(trajectory)]):
        if not end:continue
        history='\n'.join(f'Step {i}: {s.observation}\nChosen action: {a}' for i,(s,a) in enumerate(trajectory[:end],1))
        prompt=(f'WebShop task: {goal}\nAttempt failed or is not yet complete.\n{history}\n'
            f'Choose one decision from step 1 to {end} to retry. Use only visible page evidence and the task constraints. '
            'Return only <step>number</step><experience>two concise sentences about what failed and what to try differently</experience>.')
        generated=policy.generate(prompt,False,seed+j,reflection=True)
        match=REFLECTION.search(generated['text'].rsplit('</think>',1)[-1])
        if match and 1<=int(match[1])<=end:
            i=int(match[1]);yield trajectory[:i-1],match[2].strip(),trajectory[i-1][1],generated

def collect_flips(episode,policy,thinking,seed,*,max_depth=3,max_branches=16,max_solutions=3):
    # Reuse the ALFWorld collector's Branch/deque tree contract; WebShop owns its
    # 15-step environment and permits rewinding the final purchase decision.
    queue=deque([Branch([], '',0)]);attempts=[];flips=[];proposals=[]
    while queue and len(attempts)<max_branches and len(flips)<max_solutions:
        branch=queue.popleft();number=len(attempts)
        result=run_episode(episode,policy,thinking,seed+number*1009,prefix=branch.prefix,
            reflection=branch.reflection,sample=branch.depth>0)
        attempts.append({**result,'depth':branch.depth,'parent':branch.parent,'attempt':number})
        if result['success']:
            if not branch.depth:break
            if not result['turns']:continue
            first=result['turns'][0];state=state_from_record(first['state']);action=first['action']
            if not first['admissible'] or action==branch.replaced_action:continue
            prompt=first['student_prompt'];key=first['prefix_sha256']
            flips.append({'task_id':episode.identifier,'split':'train','seed':seed,'attempt':number,
                'parent':branch.parent,'depth':branch.depth,'prefix_sha256':key,
                'student_prompt':prompt,'teacher_prompt':prompt+f'\nExperience from the previous attempt:\n{branch.reflection}\nA successful action at this state was <action>{action}</action>. Use the evidence to produce a response of your own.',
                'reflection':branch.reflection,'original_action':branch.replaced_action,'corrected_action':action,
                'admissible_actions':list(state.actions),'has_search_bar':state.has_search_bar,
                'action_type':action_type(action),'terminal_score':result['score'],'state':asdict(state)})
            continue
        if branch.depth>=max_depth:continue
        trajectory=[*branch.prefix,*[(state_from_record(t['state']),t['action']) for t in result['turns']]]
        for prefix,advice,replaced,generation in propose_rewinds(trajectory,episode.goal,policy,seed+number*1009+700):
            proposals.append({'parent':number,'rollback_step':len(prefix)+1,'generation':generation})
            queue.append(Branch(prefix,advice,branch.depth+1,parent=number,replaced_action=replaced))
    return {'task_id':episode.identifier,'split':'train','seed':seed,'attempts':attempts,'flips':flips,'reflections':proposals}
