"""Deterministic train-only summaries and whole-rule playbook budgeting."""
import re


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


def whole_rule_playbook(text,tokenizer):
    markers=list(re.finditer(r'(?m)^\s*(\d{1,2})[.)]\s+',text));rules=[]
    for index,match in enumerate(markers):
        if int(match.group(1))!=len(rules)+1:break
        end=markers[index+1].start() if index+1<len(markers) else len(text)
        body=text[match.end():end].strip()
        if body:rules.append(body)
    # One generation only. Budget adjustment may retain whole leading rules,
    # never solicit a revised answer or use development feedback.
    for number in range(min(15,len(rules)),9,-1):
        value='\n'.join(f'{i+1}. {rule}' for i,rule in enumerate(rules[:number]))+'\n'
        count=len(tokenizer.encode(value,add_special_tokens=False))
        if 400<=count<=600:return value,number,count
    raise ValueError('Single generated playbook did not meet the 10–15 rule / 400–600 token protocol')
