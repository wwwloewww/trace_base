"""Conservative, text-only conversion of the official Travel plan notation.

Diagnostic use only: no database, task metadata, model, inferred prices or plan
repairs. Unknown or ambiguous input is rejected rather than silently dropped.
The live rollout grader is deliberately unchanged.
"""
import re


class PlanFormatError(ValueError):
    pass


def clean(line):
    line=re.sub(r'\*\*([^*]+)\*\*',r'\1',line).strip()
    return re.sub(r'^[-*]\s+(?=\w|\d)', '', line)


def parts(text):
    result=[];start=0;stack=[];pairs={')':'(', '）':'（', ']':'[', '】':'【'}
    for i,c in enumerate(text):
        if c in ('(','（','[','【'):stack.append(c)
        elif c in pairs:
            if not stack or stack.pop()!=pairs[c]:raise PlanFormatError('Unbalanced detail brackets')
        elif c in (',','，')and not stack:
            if c==',' and i and text[i-1].isdigit() and re.match(r'\d{3}(?:\D|$)',text[i+1:]):continue
            result.append(text[start:i].strip());start=i+1
    if stack:raise PlanFormatError('Unbalanced detail brackets')
    result.append(text[start:].strip())
    if any(not value for value in result):raise PlanFormatError('Empty detail field')
    return result


def money(text):
    value=text.strip()
    if value.lower()in ('free','免费'):return 0
    match=re.fullmatch(r'(?:[￥¥]|RMB\s*|CNY\s*)?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:RMB|CNY|元)?\s*(?:/(?:person|人|room|间|night|晚)(?:/(?:night|晚))?)?',value,re.I)
    if not match:raise PlanFormatError('Missing or ambiguous explicit price')
    number=float(match.group(1).replace(',',''))
    return int(number)if number.is_integer()else number


def route(text):
    values=re.split(r'\s+-\s+|\s*→\s*',text)
    if len(values)!=2 or not all(s.strip()for s in values):raise PlanFormatError('Ambiguous explicit route')
    return {'from':values[0].strip(),'to':values[1].strip()}


def activity(kind,text):
    kind=kind.strip()
    if kind=='buffer':return {'description':text.strip()}
    fields=parts(text)
    if kind=='travel_intercity_public':
        if len(fields)!=3:raise PlanFormatError('Intercity activity needs mode/number, route and price')
        match=re.fullmatch(r'(flight|train)\s+([A-Za-z0-9]+)',fields[0],re.I)
        if not match:raise PlanFormatError('Unrecognized explicit transport identifier')
        return {'mode':match.group(1).lower(),'number':match.group(2),**route(fields[1]),'cost':money(fields[2])}
    if kind=='travel_city':
        if len(fields)!=4:raise PlanFormatError('City travel needs route, distance, duration and price')
        return {**route(fields[0]),'distance':fields[1],'duration':fields[2],'cost':money(fields[3])}
    if kind=='attraction':
        if len(fields)!=2:raise PlanFormatError('Attraction needs explicit name and price')
        return {'name':fields[0],'cost':money(fields[1])}
    if kind=='meal':
        if len(fields)!=3:raise PlanFormatError('Meal needs type, name and price')
        aliases={'breakfast':'breakfast','lunch':'lunch','dinner':'dinner','早餐':'breakfast','午餐':'lunch','晚餐':'dinner'}
        meal=aliases.get(fields[0].lower())
        if meal is None:raise PlanFormatError('Unknown explicit meal type')
        return {'meal_type':meal,'name':fields[1],'cost':money(fields[2])}
    if kind=='hotel':
        if len(fields)!=2:raise PlanFormatError('Hotel activity needs action and name')
        return {'activity':fields[0],'name':fields[1]}
    raise PlanFormatError('Unknown activity type')


BUDGET_NAMES={
    'transportation':'transportation','交通':'transportation','交通费用':'transportation',
    'accommodation':'accommodation','住宿':'accommodation','住宿费用':'accommodation',
    'meals':'meals','餐饮':'meals','餐饮费用':'meals',
    'attractions & tickets':'attractions_and_tickets','attractions and tickets':'attractions_and_tickets',
    '景点门票':'attractions_and_tickets','景点与门票':'attractions_and_tickets',
    'other':'other','其他':'other','total estimated budget':'total_estimated_budget','预计总预算':'total_estimated_budget','总预算':'total_estimated_budget'}


def budget_money(text):
    # The official system-prompt example appends calculations after a stated
    # amount. Copy that amount; do not recompute or "correct" its arithmetic.
    match=re.match(r'((?:[￥¥]|RMB\s*|CNY\s*)?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:RMB|CNY|元)?)(.*)$',text.strip(),re.I)
    if not match:raise PlanFormatError('Missing explicit budget amount')
    suffix=match.group(2).strip()
    if suffix and suffix[0]not in ('.','。',';','；','(','（'):raise PlanFormatError('Ambiguous budget amount')
    return money(match.group(1).strip())


def parse_native_travel_plan(text):
    matches=re.findall(r'<plan>(.*?)</plan>',text,re.S)
    if len(matches)!=1:raise PlanFormatError('Exactly one complete official plan block is required')
    budget={};days=[];current=None;accommodation_seen=set();in_budget=False
    for original in matches[0].splitlines():
        line=clean(original)
        if not line or re.fullmatch(r'[-=]{3,}',line):continue
        if line.rstrip(':：').lower()in ('budget summary','预算汇总','预算概览','预算总览'):
            in_budget=True;continue
        day=re.fullmatch(r'Day\s+(\d+)\s*[:：]?',line,re.I)
        if day:
            current={'day_number':int(day.group(1)),'activities':[]};days.append(current);in_budget=False;continue
        timeline=re.fullmatch(r'(\d{2}:\d{2})\s*[-–]\s*(\d{2}:\d{2})\s*\|\s*([a-z_]+)\s*\|\s*(.+)',line)
        if timeline:
            if current is None:raise PlanFormatError('Activity precedes day header')
            kind=timeline.group(3);current['activities'].append({'time_slot':timeline.group(1)+'-'+timeline.group(2),'type':kind,'details':activity(kind,timeline.group(4))});continue
        field=re.fullmatch(r'([^:：]+)[:：]\s*(.*)',line)
        if not field:raise PlanFormatError('Unrecognized plan line; nothing was silently omitted')
        label,value=field.group(1).strip().lower(),field.group(2).strip()
        if label=='current city':
            if current is None or not value or 'current_city'in current:raise PlanFormatError('Missing or duplicate current city')
            current['current_city']=value;continue
        if label=='accommodation'and current is not None and not in_budget:
            if len(days)in accommodation_seen:raise PlanFormatError('Duplicate accommodation field')
            accommodation_seen.add(len(days))
            if value!='-':
                fields=parts(value)
                if len(fields)!=2:raise PlanFormatError('Accommodation needs explicit name and price')
                current['accommodation']={'name':fields[0],'price_per_night':money(fields[1])}
            continue
        if label=='currency':
            if value.upper()not in ('CNY','RMB'):raise PlanFormatError('Unsupported explicit currency')
            budget['currency']='CNY';continue
        key=BUDGET_NAMES.get(label)
        if key is None:raise PlanFormatError('Unknown plan field')
        if key in budget:raise PlanFormatError('Duplicate budget component')
        budget[key]=budget_money(value)
        if re.search(r'RMB|CNY|元|[￥¥]',value,re.I):budget.setdefault('currency','CNY')
    # The official native example omits "Other". Preserve absent components
    # as absent; never synthesize a zero or calculate a missing total.
    if 'total_estimated_budget'not in budget:raise PlanFormatError('Missing explicit budget total')
    if not days or any('current_city'not in d or not d['activities']for d in days)or len(accommodation_seen)!=len(days):
        raise PlanFormatError('Incomplete explicit daily plan')
    return {'budget_summary':budget,'daily_plans':days}
