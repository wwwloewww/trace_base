"""Frozen matched logical batches for the two new benchmark tracks."""
import math
import random

R1_GROUPS=('unanchored-kv','m1','unanchored-lora','dormant-lora','offline-sft-kv','offline-sft-lora')


def completion_cross_entropy(student,prompt,completion):
    """Every completion position, including actual EOS, uses its causal logit."""
    import torch
    from torch.nn import functional as F
    if prompt.ndim!=1 or completion.ndim!=1 or not prompt.numel() or not completion.numel():
        raise ValueError('Nonempty one-dimensional prompt and completion required')
    inputs=torch.cat((prompt,completion[:-1])).unsqueeze(0)
    logits=student(input_ids=inputs,use_cache=False,logits_to_keep=completion.numel()).logits.float()
    return F.cross_entropy(logits[0],completion)


def logical_batches(group,n1,n2=0,*,seed=17,epochs=None):
    if group not in (*R1_GROUPS,'m2') or n1<4:raise ValueError('Invalid frozen training schedule')
    if epochs is not None and (type(epochs) is not int or epochs not in (1,2)):
        raise ValueError('Only the frozen one/two epoch schedules are allowed')
    # All six groups consume exactly the same W permutation, regardless of
    # whether they consume D. Independent streams cannot perturb the W deck.
    wake=list(range(n1));dorm=list(range(n1))
    random.Random(seed).shuffle(wake);random.Random(seed+1).shuffle(dorm)
    if group!='m2':
        for epoch in range(epochs or 1):
            for start in range(0,n1,4):
                w=wake[start:start+4];d=dorm[start:start+4]
                yield [(rank,'wake_r1',idx) for rank,idx in enumerate(w)]+(
                    [] if group.startswith('unanchored') else [(rank+4,'dorm_r1',idx) for rank,idx in enumerate(d)])
        return
    if n2<2:raise ValueError('M2 needs a separately admitted R2 pool')
    decks={};rounds={}
    def draw(label,count,width):
        deck=decks.setdefault(label,[])
        while len(deck)<width:
            fresh=list(range(count));r=rounds.get(label,0)
            random.Random(f'{seed}:{label}:{r}').shuffle(fresh)
            # Keep every row before advancing to the next epoch.
            deck.extend(fresh);rounds[label]=r+1
        chosen=deck[:width];del deck[:width];return chosen
    for _ in range(math.ceil((epochs if epochs is not None else 1.1)*n2/2)):
        rows=[]
        for rank,(label,count,width) in enumerate((('wake_r2',n2,2),('wake_r1',n1,2),('dorm_r1',n1,2),('dorm_r2',n2,2))):
            rows.extend((rank*2+i,label,index) for i,index in enumerate(draw(label,count,width)))
        yield rows


def validate_pools(pools,*,benchmark,round_id,amendment=None,r1_through_pass=None):
    from .benchmark_pools import prompt_hash
    limits={'bfcl':(160,240,40),'deepplanning':(120,200,24)}
    if benchmark not in limits or round_id not in (1,2):raise ValueError('Unknown benchmark or round')
    lower,upper,min_r2=limits[benchmark];n1=len(pools['wake_r1'])
    if amendment is not None:
        from .bfcl_admission import r1_epochs,r2_minimum
        min_r2=r2_minimum(benchmark,amendment=amendment)
        r1_epochs(n1,r1_through_pass,amendment);lower,upper=64,240
    if not lower<=n1<=upper or len(pools['dorm_r1'])!=n1:raise ValueError('R1 pool has not met frozen admission')
    roles={};states={}
    for stream,rows in pools.items():
        if stream not in {'wake_r1','dorm_r1','wake_r2','dorm_r2'}:raise ValueError('Unknown pool stream')
        role='train_r2' if stream.endswith('r2') else 'train_r1';seen=set()
        for row in rows:
            key=(row['task_id'],row['prompt_sha256'])
            if (key in seen or row['source_split']!=role or not row['strict_branch_success']
                    or row['root_success'] or not row['completion_ids']
                    or prompt_hash(row['student_input_ids'])!=row['prompt_sha256']):
                raise ValueError('Invalid strict training-pool provenance')
            seen.add(key);roles.setdefault(role,set()).add(row['task_id'])
            if stream.startswith('dorm'):
                if row['teacher_input_ids']!=row['student_input_ids'] or row['teacher_prompt']!=row['student_prompt']:
                    raise ValueError('Dorm teacher/student mismatch')
            elif row['teacher_input_ids']==row['student_input_ids']:raise ValueError('Wake has no privileged context')
        states[stream]=seen
    if roles.get('train_r1',set())&roles.get('train_r2',set()):raise ValueError('R1/R2 task overlap')
    for suffix in ('r1','r2'):
        if states.get('wake_'+suffix,set())&states.get('dorm_'+suffix,set()):raise ValueError('Wake/dorm state overlap')
    if round_id==2:
        n2=len(pools['wake_r2'])
        if n2<min_r2 or len(pools['dorm_r2'])!=n2:raise ValueError('R2 pool has not met frozen admission')


def lr_multiplier(step,total,*,warmup=4,floor=.1):
    if not 1<=step<=total:raise ValueError('Step outside frozen schedule')
    if step<=warmup:return step/warmup
    return floor+(1-floor)*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))
