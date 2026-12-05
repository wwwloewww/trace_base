"""WebShop-specific neutral cache, matched 188-row schedule and policy."""
import hashlib
import json
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path
import torch
from torch.nn import functional as F
from .webshop_rollout import WebShopPolicy
from .webshop_env import WebShopState,legal_action,parse_action

NEUTRAL_PROMPT=("<|im_start|>user\n"
    "Assist with the WebShop shopping task. Use page observations and available actions. "
    "Follow the user requirements and choose valid actions very carefully.<|im_end|>\n")

def neutral_ids(tokenizer):
    ids=tokenizer.encode(NEUTRAL_PROMPT,add_special_tokens=False)
    expected=tokenizer.apply_chat_template([{'role':'user','content':NEUTRAL_PROMPT.split('user\n',1)[1].split('<|im_end|>')[0]}],
        tokenize=False,add_generation_prompt=False)
    assert expected==NEUTRAL_PROMPT and len(ids)==32
    return ids

def schedule(seed=17):
    rng=random.Random(seed);wake=rng.sample(range(188),188);dorm=rng.sample(range(188),188)
    return [(wake[i:i+4],dorm[i:i+4]) for i in range(0,188,4)]

def draw_seed(step,rank):return 17+step*8+rank

def learning_rate_ratio(step):
    if step<=4:return step/4
    return .1+.9*.5*(1+math.cos(math.pi*(step-4)/43))

def generation_inputs(policy,ids):
    prepared,_=policy.prepare_turn(ids)
    # HF does not advance caller-supplied position_ids during generation.
    # Let it recompute them from the growing mask, which includes the KV slots.
    prepared.pop('position_ids',None)
    return prepared

@contextmanager
def inference_checkpointing_disabled(model):
    # Native HF checkpoint layers otherwise drop past_key_values even inside
    # inference_mode when LoRA has left those layers in training mode.
    states=[(module,module.gradient_checkpointing) for module in model.modules()
        if hasattr(module,'gradient_checkpointing')]
    try:
        for module,_ in states:module.gradient_checkpointing=False
        yield
    finally:
        for module,value in states:module.gradient_checkpointing=value

def load_pools(folder,gate):
    expected={'wake':'101b3cc78c9ec22981ca57e04efb2928645e5d0d8c46e70e51f280f7a357d680',
        'dorm':'c0884831a65de4c9a16ceaece70d80bff82b1bd954c85296de0736133bc9f6f4'}
    pools={}
    for kind,digest in expected.items():
        file=Path(folder)/(kind+'.jsonl');assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
        rows=[json.loads(line) for line in file.read_text().splitlines()];assert len(rows)==188
        for row in rows:
            gate.require(row['task_id'],'train');assert row['terminal_score']==1.0
            assert hashlib.sha256(row['student_prompt'].encode()).hexdigest()==row['prefix_sha256']
            action=row['corrected_action'] if kind=='wake' else row['action']
            assert legal_action(action,WebShopState('',tuple(row['admissible_actions']),row['has_search_bar'],()))
            if kind=='wake':assert action!=row['original_action'] and row['teacher_prompt']!=row['student_prompt']
            else:assert row['teacher_prompt']==row['student_prompt']
        pools[kind]=rows
    keys=lambda rows:{(r['task_id'],r['prefix_sha256']) for r in rows}
    assert not keys(pools['wake'])&keys(pools['dorm'])
    return pools

class TrainingPolicy(WebShopPolicy):
    def generate(self,prompt,thinking,seed,*,training_sample=False,**unused):
        assert not thinking
        ids=self.encode(prompt,False);torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        options={'max_new_tokens':1024 if training_sample else 96,'do_sample':training_sample}
        if training_sample:options.update(temperature=1.,top_p=1.,top_k=0)
        from torch.nn.attention import sdpa_kernel,SDPBackend
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION),inference_checkpointing_disabled(self.model):
            torch.manual_seed(seed);prepared=generation_inputs(self,ids)
            output=self.model.generate(**prepared,**options)
        tokens=output[0,ids.input_ids.shape[-1]:].tolist()
        return {'text':self.tokenizer.decode(tokens,skip_special_tokens=False),'token_ids':tokens,
            'visible_empty':not self.tokenizer.decode(tokens,skip_special_tokens=True).strip(),
            'token_count':len(tokens),'truncated':len(tokens)==options['max_new_tokens'],
            'settings':options,'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}

def offline_target(tokenizer,action):
    ids=tokenizer.encode(f'<action>{action}</action>',add_special_tokens=False)
    return ids+[tokenizer.eos_token_id]

def completion_sft(student,prompt,target):
    inputs=torch.cat((prompt,target[:-1]))[None]
    logits=student(input_ids=inputs,use_cache=False,logits_to_keep=target.numel()).logits[0]
    return F.cross_entropy(logits.float(),target)

def generation_valid(text,row):
    action=parse_action(text)
    state=WebShopState('',tuple(row['admissible_actions']),row['has_search_bar'],())
    return action,legal_action(action,state)
