"""Deterministic train-only summaries and whole-rule playbook budgeting."""
import re

PLAYBOOK_BUDGET_EXCEPTION={
    'name':'bfcl-main4-text-playbook354-v1-20261210',
    'authorization':'User accepted the existing 354-token twelve-rule single generation on 2026-12-10',
    'source_pool_manifest_sha256':'ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c',
    'base_selection_sha256':'265a621ae153ebb0a708e8252beff9bd5c7fcdd4b12da4667441f7d3cb66ed06',
    'split_sha256':'76db9458f85227e8fcbac68822f052d8e3227ca8f4737c360d404818b5494177',
    'source_cache_sha256':'3f3ce1c5bfd6ecef6d789ace08ae254fc3dda41383725d54bc958bdcefa8273a',
    'rule_count':12,'token_count':354,'generation_calls':1,
    'new_generation_allowed':False,'original_token_budget':[400,600],
}


def validate_playbook_exception(value,*,source_cache_sha256,pool_sha256,base_sha256,split_sha256):
    if (value!=PLAYBOOK_BUDGET_EXCEPTION or source_cache_sha256!=value['source_cache_sha256']
            or pool_sha256!=value['source_pool_manifest_sha256'] or base_sha256!=value['base_selection_sha256']
            or split_sha256!=value['split_sha256']):
        raise PermissionError('Playbook budget exception is restricted to the approved single cached generation')


def privileged_difference(student,teacher):
    if student==teacher:raise ValueError('Wake context has no privilege')
    prefix=0
    for a,b in zip(student,teacher):
        if a!=b:break
        prefix+=1
    suffix=0;limit=min(len(student),len(teacher))-prefix
    for a,b in zip(reversed(student),reversed(teacher)):
        if suffix>=limit or a!=b:break
        suffix+=1
    text=teacher[prefix:len(teacher)-suffix if suffix else None]
    return re.sub(r'<\|[^>]*\|>','',text).strip()


def whole_rule_playbook(text,tokenizer,*,budget_exception=None,source_cache_sha256=None,
                        pool_sha256=None,base_sha256=None,split_sha256=None):
    markers=list(re.finditer(r'(?m)^\s*(\d{1,2})[.)]\s+',text));rules=[]
    for index,match in enumerate(markers):
        if int(match.group(1))!=len(rules)+1:break
        end=markers[index+1].start() if index+1<len(markers) else len(text)
        body=text[match.end():end].strip()
        if body:rules.append(body)
    if budget_exception is not None:
        validate_playbook_exception(budget_exception,source_cache_sha256=source_cache_sha256,
            pool_sha256=pool_sha256,base_sha256=base_sha256,split_sha256=split_sha256)
        value='\n'.join(f'{i+1}. {rule}' for i,rule in enumerate(rules))+'\n'
        count=len(tokenizer.encode(value,add_special_tokens=False))
        if len(rules)!=12 or count!=354:raise PermissionError('Approved playbook must retain exactly twelve complete rules and 354 tokens')
        return value,12,count
    # One generation only. Budget adjustment may retain whole leading rules,
    # never solicit a revised answer or use development feedback.
    for number in range(min(15,len(rules)),9,-1):
        value='\n'.join(f'{i+1}. {rule}' for i,rule in enumerate(rules[:number]))+'\n'
        count=len(tokenizer.encode(value,add_special_tokens=False))
        if 400<=count<=600:return value,number,count
    raise ValueError('Single generated playbook did not meet the 10–15 rule / 400–600 token protocol')
