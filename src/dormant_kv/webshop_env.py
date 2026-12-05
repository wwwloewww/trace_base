"""Native LEAFE WebShop adapter with explicit task gates and deterministic replay.

The product catalogue is shared infrastructure. Sealed task IDs are never reset,
rendered or used for scoring. No network server or user-simulator API is used.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
import hashlib
import importlib
import json
from pathlib import Path
import random
import re
import sys


TASK_ID=re.compile(r'webshop-small-env1000-goal-(\d{5,})\Z')
ACTION=re.compile(r'<action>\s*((?:search|click)\[[^\]\n]+\])\s*</action>',re.I)

def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))

def task_id(index):
    return f'webshop-small-env1000-goal-{index:05d}'

def task_index(value):
    match=TASK_ID.fullmatch(value)
    if not match:raise ValueError('Invalid fixed-seed WebShop task ID')
    return int(match[1])

class TaskGate:
    def __init__(self,manifest):
        self.manifest=json.loads(Path(manifest).read_text()) if not isinstance(manifest,dict) else manifest
        payload={k:v for k,v in self.manifest.items() if k!='manifest_sha256'}
        assert hashlib.sha256(canonical(payload).encode()).hexdigest()==self.manifest['manifest_sha256']
        self.parts={k:set(v) for k,v in self.manifest['partitions'].items()}
        assert set(self.parts)=={'train','dev','test'}
        assert all(not self.parts[a]&self.parts[b] for a,b in (('train','dev'),('train','test'),('dev','test')))
        assert self.manifest['environment_seed']==1000 and self.manifest['data_size']=='small'
    def require(self,identifier,split):
        if split not in ('train','dev'):raise PermissionError('WebShop test is sealed')
        if identifier not in self.parts[split]:raise PermissionError('Task outside the requested allowed split')
        return task_index(identifier)

@dataclass(frozen=True)
class WebShopState:
    observation:str
    actions:tuple[str,...]
    has_search_bar:bool
    clickables:tuple[str,...]
    score:float=0.0
    done:bool=False
    @property
    def sha256(self):return hashlib.sha256(canonical(asdict(self)).encode()).hexdigest()

def parse_action(text,*,thinking=False):
    """Parse only the final action, never examples inside private thinking."""
    # Qwen's thinking chat template puts the opening tag in the INPUT prompt.
    # A truncated completion can therefore lack both tags, while quoting an action.
    if thinking and '</think>' not in text:return None
    tail=text.rsplit('</think>',1)[-1]
    if '<think>' in tail:return None
    matches=ACTION.findall(tail)
    return matches[0].strip().lower() if len(matches)==1 else None

def legal_action(action,state):
    if state.done or not action:return False
    if action.startswith('search[') and action.endswith(']'):
        return state.has_search_bar and bool(action[7:-1].strip())
    return action in state.actions

def action_type(action):
    if not action:return 'unparsed'
    if action.startswith('search['):return 'search'
    arg=action[6:-1] if action.startswith('click[') else ''
    if arg=='buy now':return 'click[Buy Now]'
    if arg in ('back to search','next >','< prev'):return 'click[Back/Next/Prev]'
    if arg in ('description','features','reviews','attributes'):return 'click[details]'
    if re.fullmatch(r'b[a-z0-9]{9}',arg):return 'click[product]'
    return 'click[option]' if arg else 'invalid'

def native_module(site):
    site=str(Path(site).resolve())
    if site not in sys.path:sys.path.insert(0,site)
    return importlib.import_module('web_agent_site.envs.web_agent_text_env')

def build_server(site,data,seed=1000):
    """Build the common catalogue/goal ordering without creating any session."""
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    module=native_module(site)
    server=module.SimServer(seed,'http://127.0.0.1:3000',str(Path(data)/'items_shuffle_1000.json'),
        str(Path(data)/'items_ins_v2_1000.json'),num_products=1000,human_goals=False)
    server._trace_random_state=random.getstate();server._trace_numpy_state=np.random.get_state()
    return module,server

class WebShopEpisode:
    def __init__(self,site,data,manifest,identifier,split,*,runtime=None,max_steps=15):
        self.gate=TaskGate(manifest);index=self.gate.require(identifier,split)
        self.identifier,self.split,self.max_steps=identifier,split,max_steps
        self.module,self.server=runtime or build_server(site,data)
        import numpy as np
        self._random_state=self.server._trace_random_state;self._numpy_state=self.server._trace_numpy_state
        owner=self
        class RestrictedNative(self.module.WebAgentTextEnv):
            def reset(native,session=None,instruction_text=None):
                selected=index if session is None else session
                owner.gate.require(task_id(int(selected)),split)
                return super().reset(session=int(selected),instruction_text=instruction_text)
        self.env=RestrictedNative(observation_mode='text',server=self.server,seed=1000,get_image=0)
        self.reset()
    def reset(self):
        import numpy as np
        random.setstate(self._random_state);np.random.set_state(self._numpy_state)
        index=self.gate.require(self.identifier,self.split)
        self.server.user_sessions.pop(str(index),None)
        obs,_=self.env.reset(session=index)
        self.goal=self.env.get_instruction_text();self.steps=0;self.score=0.0;self.done=False
        self.current=self._snapshot(obs);return self.current
    def _snapshot(self,observation):
        available=self.env.get_available_actions();clicks=tuple(available.get('clickables',[]))
        actions=tuple(f'click[{x}]' for x in clicks if x!='search')
        if available.get('has_search_bar'):actions=('search[<your query>]',)+actions
        return WebShopState(observation,() if self.done else actions,
            bool(available.get('has_search_bar')) and not self.done,() if self.done else clicks,self.score,self.done)
    def step(self,action):
        if self.done:raise RuntimeError('Cannot step a terminated WebShop episode')
        if self.steps>=self.max_steps:raise RuntimeError('WebShop step budget exhausted')
        self.steps+=1
        obs,score,done,_=self.env.step(action or '__unparsed__')
        self.score=float(score);self.done=bool(done)
        self.current=self._snapshot(obs);return self.current
    def replay(self,prefix):
        self.reset()
        for expected,action in prefix:
            if self.current!=expected:raise ValueError('WebShop replay diverged before an action')
            self.step(action)
        return self.current
