"""Strict train-only wake/dorm candidates from verified counterfactual branches."""
import hashlib
import json


def prompt_hash(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def branch_candidates(branch,policy,*,source_split,root_success,source_sha256,benchmark='bfcl'):
    if source_split not in {'train_r1','train_r2'}:
        raise PermissionError('Only frozen training roles may supply training pairs')
    if benchmark not in {'bfcl','deepplanning'}:raise ValueError('Unknown benchmark pool domain')
    if root_success or not branch['success']:return [],[]
    triggers=[i for i,step in enumerate(branch['steps']) if step.get('trigger')]
    if not triggers:return [],[]
    wake=[];dorm=[]
    eos=policy.model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    for index,step in enumerate(branch['steps']):
        tokens=step['token_ids']
        # Offline targets must include actual model EOS; never append an EOS to
        # a truncated or malformed action and present it as a successful target.
        if (not tokens or tokens[-1] not in eos or step.get('parse_error')
                or any(str(x).startswith('Error during execution:') for x in step.get('execution_results',[]))):
            continue
        student=policy.encode(step['messages'],step['tools']).input_ids[0].tolist()
        teacher_messages=step['teacher_messages'] if step.get('trigger') else step['messages']
        teacher=policy.encode(teacher_messages,step['tools']).input_ids[0].tolist()
        labels=('query','submission') if benchmark=='deepplanning' else ('tool','clarification_or_final')
        row={'task_id':branch['task_id'],'source_split':source_split,'source_branch_sha256':source_sha256,
             'strict_branch_success':True,'root_success':False,'step_index':index,
             'action_class':labels[0] if step['calls'] else labels[1],
             'student_input_ids':student,'teacher_input_ids':teacher,
             'student_prompt':policy.tokenizer.decode(student,skip_special_tokens=False),
             'teacher_prompt':policy.tokenizer.decode(teacher,skip_special_tokens=False),
             'completion_ids':tokens,'prompt_sha256':prompt_hash(student)}
        if step.get('trigger'):
            if teacher==student:raise ValueError('Wake state has no counterfactual privilege')
            wake.append(row)
        elif index>triggers[0]:
            assert teacher==student and row['teacher_prompt']==row['student_prompt']
            dorm.append(row)
    return wake,dorm


def balanced_dorm(wake,candidates,*,seed=17):
    """Exact count, no duplicates/wake overlap; balanced action-class coverage."""
    exclude={(r['task_id'],r['prompt_sha256']) for r in wake}
    unique={}
    for row in candidates:
        key=(row['task_id'],row['prompt_sha256'])
        if key in exclude:continue
        if row['teacher_input_ids']!=row['student_input_ids'] or row['teacher_prompt']!=row['student_prompt']:
            raise ValueError('Dorm teacher must be the frozen bare policy at the same state')
        if row['source_split'] not in {'train_r1','train_r2'} or not row['strict_branch_success'] or row['root_success']:
            raise ValueError('Dorm provenance is not a strict train flip')
        unique.setdefault(key,row)
    groups={}
    for key,row in unique.items():groups.setdefault(row['action_class'],[]).append(row)
    for rows in groups.values():
        rows.sort(key=lambda row:hashlib.sha256(f"{seed}:{row['task_id']}:{row['prompt_sha256']}".encode()).hexdigest())
    if len(groups)<2 or len(unique)<len(wake):raise ValueError('Insufficient distinct balanced dorm candidates')
    result=[];classes=sorted(groups)
    minimum,remainder=divmod(len(wake),len(classes))
    for index,label in enumerate(classes):
        quota=minimum+int(index<remainder)
        if len(groups[label])<quota:raise ValueError('Insufficient action-class coverage for balanced dorm')
        groups[label]=groups[label][:quota]
    while len(result)<len(wake):
        progressed=False
        for label in classes:
            if groups[label] and len(result)<len(wake):
                result.append(groups[label].pop(0));progressed=True
        if not progressed:raise ValueError('Insufficient dorm candidates')
    return result
