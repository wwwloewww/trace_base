"""Pure local transport/projection helpers. No benchmark, network or model imports."""
import hashlib,json,re


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def train_projection(text,allowed):
    """Lexically scan an array; deserialize only allowlisted top-level task objects.

    Raw source bytes necessarily contain all official objects. Unselected bodies
    are never JSON-decoded, returned, bundled, or passed to a model/evaluator.
    Top-level id is read as a scalar; nested ids cannot select an object.
    """
    decoder=json.JSONDecoder();allowed=set(allowed);rows={};i=0
    def whitespace(k):
        while k<len(text)and text[k].isspace():k+=1
        return k
    i=whitespace(i)
    if text[i]!='[':raise ValueError('Expected task array')
    i+=1
    while True:
        i=whitespace(i)
        if text[i]==']':break
        if text[i]==',':i=whitespace(i+1)
        if text[i]!='{':raise ValueError('Expected task object')
        start=i;depth=0;quoted=False;escaped=False;identity=None
        while i<len(text):
            c=text[i]
            if quoted:
                if escaped:escaped=False
                elif c=='\\':escaped=True
                elif c=='"':quoted=False
            elif c=='"':
                # At object depth one, a quoted token followed by ':' is a key.
                if depth==1:
                    key,end=decoder.raw_decode(text,i);after=whitespace(end)
                    if key=='id'and text[after:after+1]==':':
                        identity,end=decoder.raw_decode(text,whitespace(after+1))
                        if not isinstance(identity,str):raise ValueError('Non-string task id')
                quoted=True
            elif c in '{[':depth+=1
            elif c in '}]':
                depth-=1
                if depth==0:
                    i+=1;break
            i+=1
        if depth or quoted:raise ValueError('Incomplete task source')
        if identity in allowed:
            if identity in rows:raise ValueError('Duplicate selected task')
            rows[identity]=json.loads(text[start:i])
    if set(rows)!=allowed:raise ValueError('Missing selected train task')
    return [rows[k]for k in sorted(allowed)]


def parse_qwen_action(text,thinking=False):
    """Never expose thoughts; reject partial/ambiguous tool calls before execution."""
    text=text.replace('<|im_end|>','').replace('<|endoftext|>','')
    if thinking:
        if '</think>'not in text:raise ValueError('Unclosed student thinking')
        text=text.split('</think>',1)[1]
    elif '</think>'in text:text=text.split('</think>',1)[1]
    blocks=re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',text,re.S)
    outside=re.sub(r'<tool_call>.*?</tool_call>','',text,flags=re.S).strip()
    if '<think>'in text or '<tool_call>'in outside or '</tool_call>'in outside:raise ValueError('Malformed action markup')
    if blocks and outside:raise ValueError('Mixed speech and tool action')
    calls=[]
    for i,block in enumerate(blocks):
        row=json.loads(block)
        if set(row)!={'name','arguments'}or not isinstance(row['name'],str)or not isinstance(row['arguments'],dict):raise ValueError('Invalid function call')
        calls.append({'id':f'call_{i}','type':'function','function':{'name':row['name'],'arguments':json.dumps(row['arguments'],ensure_ascii=False)}})
    if not calls and not outside:raise ValueError('Empty action')
    return {'role':'assistant','content':outside,'tool_calls':calls}if calls else{'role':'assistant','content':outside}


def canonical_episode(messages,generations,termination,reward):
    """Semantic transcript incl. exact generated ids, excluding clocks/request ids."""
    normalized=[];mapping={}
    for m in messages:
        row={k:v for k,v in m.items()if k in ('role','content','benchmark_tool_error')}
        if m.get('tool_calls'):
            calls=[]
            for c in m['tool_calls']:
                identity='call_'+str(len(mapping));mapping[c['id']]=identity
                calls.append({'id':identity,'function':{'name':c['function']['name'],'arguments':json.loads(c['function']['arguments'])}})
            row['tool_calls']=calls
        if m['role']=='tool':row['tool_call_id']=mapping[m['tool_call_id']]
        normalized.append(row)
    return {'messages':normalized,'generation_token_ids':[g['token_ids']for g in generations],
            'termination':termination,'reward':reward}
