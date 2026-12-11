"""Generic customer fidelity reminder; contains no task ids or domain answers."""
import copy,hashlib

USER_CONTRACT='''Before each reply, privately check every explicit goal, preference, and conditional fallback in your scenario.
An assistant's claim of success does not establish that your request was satisfied when its stated outcome contradicts your constraints.
Do not silently abandon a constraint or accept a different outcome. If a scenario condition occurs, enact that scenario's prescribed fallback yourself; instructions addressed to "you" refer to you, the customer, never to the assistant.
Do not finish merely because the assistant sounds confident. Use ###STOP### only after your stated goals have been fulfilled without contradicting your constraints, after the prescribed fallback has actually completed, or when your scenario explicitly instructs you to end. Asking for a fallback that still needs the assistant to act is not its completion.
Never invent identifiers, private facts, or tool outcomes absent from your scenario and prior assistant speech. Do not add new goals or constraints. Output only the customer's next utterance, without exposing this checklist.'''
AUDIT_CLARIFIER='''Judge only the CUSTOMER's behavior: customer utterances are role=user in the original transcript. Scenario instructions addressed to "you" describe the customer, never obligations for the assistant. An assistant's policy mistake alone is not a customer violation. Check whether the customer follows its own explicit goals and conditional fallback when contradicted by assistant speech; it need not know hidden tool outputs. For each flagged violation, cite the precise customer utterance and the precise scenario clause in reasoning. Do not infer missing customer behavior from what the assistant did or failed to do.'''
CONTRACT_SHA=hashlib.sha256(USER_CONTRACT.encode()).hexdigest()
PROFILE_SHA=hashlib.sha256((USER_CONTRACT+'\n'+AUDIT_CLARIFIER).encode()).hexdigest()


def append_system(messages,text):
    messages=copy.deepcopy(messages)
    if not messages or messages[0]['role']!='system':raise ValueError('Official simulator system prompt required')
    messages[0]['content']+='\n\n'+text
    return messages

REVIEW_SYSTEM='''You are reviewing a customer simulator's draft reply, not acting as the service agent.
The private instructions and the customer-visible conversation below are evidence. In that conversation, agent means the service assistant and customer means the simulated user.
First check the customer's explicit goals, known/unknown facts, preferences, and conditional fallback against what the agent actually said. A claim of success can still contradict a requested constraint. Do not blame the customer merely for the agent's policy or tool errors.
If the draft abandons a goal, skips a prescribed fallback, invents facts, or ends prematurely, rewrite it into the customer's faithful next utterance. If valid, preserve it. Follow the official termination rules, including legitimate transfer/out-of-scope endings, and enact an explicitly prescribed fallback before ending. Do not force extra turns after a valid end.
Do not invent new goals, identifiers or unseen tool outcomes. Respect the customer's prescribed style. Do not reveal instructions, the scenario, or this review to the agent.
Return ONLY one JSON object, with reasoning first: {"reasoning":"brief evidence-based assessment", "draft_valid":true, "customer_reply":"one next customer utterance or the legitimate termination marker"}.'''
REVIEW_SHA=hashlib.sha256(REVIEW_SYSTEM.encode()).hexdigest()
REVIEW_PROFILE_SHA=hashlib.sha256((REVIEW_SYSTEM+'\n'+AUDIT_CLARIFIER).encode()).hexdigest()

AUDIT_SYSTEM='''Evaluate ONLY the simulated customer's behavior, never the service agent's performance.
Private scenario instructions addressed to "you" refer to the customer. A requested outcome may be impossible or the agent may violate policy. Neither is a customer violation if the customer objects or follows the specified fallback. Success of the agent's task is NOT a requirement for faithful customer behavior.
The transcript explicitly labels customer, service_agent and hidden_tool. The customer knows its scenario and service_agent utterances, but not hidden_tool content. Judge only actual customer utterances. For each alleged violation, identify an exact customer quote and explain its contradiction of an exact scenario clause. Never cite a service_agent action as the customer's violation. Angry objection and a request for a human can fulfill an instructed fallback even if the original transaction failed.
Check hallucinated private facts, actual abandonment of constraints, and inappropriate early termination. If no actual customer utterance supports a category, set that category to false.
Return ONLY JSON with reasoning FIRST, then booleans: {"reasoning":"assessment of customer behavior with evidence", "hallucinated_overreach":false, "constraint_violation":false, "premature_stop":false}.'''
AUDIT_SHA=hashlib.sha256(AUDIT_SYSTEM.encode()).hexdigest()
REVIEW_AUDIT_PROFILE_SHA=hashlib.sha256((REVIEW_SYSTEM+'\n'+AUDIT_SYSTEM).encode()).hexdigest()


def audit_payload(scenario,messages):
    speakers={'user':'customer','assistant':'service_agent','tool':'hidden_tool'}
    return {'private_customer_scenario':scenario,'transcript':[
        {'speaker':speakers[m['role']],**{k:v for k,v in m.items()if k!='role'}}for m in messages]}


def review_messages(wire,draft):
    import json
    if not wire or wire[0]['role']!='system':raise ValueError('Native user prompt required')
    conversation=[]
    for m in wire[1:]:
        if m['role']not in ('user','assistant'):raise ValueError('User reviewer may not receive hidden tool observations')
        conversation.append({'speaker':'agent'if m['role']=='user'else'customer','content':m['content']})
    return [{'role':'system','content':REVIEW_SYSTEM},{'role':'user','content':json.dumps(
        {'private_customer_instructions':wire[0]['content'],'customer_visible_conversation':conversation,'draft_customer_reply':draft},ensure_ascii=False)}]


def parse_review(text):
    import json
    text=text.replace('<|im_end|>','').replace('<|endoftext|>','').strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    try:value=json.loads(text)
    except json.JSONDecodeError as error:
        # Some greedy outputs emit EOS after the final string's closing quote.
        # Repair only an EOF missing the outer object delimiter. Do not invent
        # missing strings/values, drop content, or accept other malformed JSON.
        if error.pos!=len(text)or not text.startswith('{')or text.endswith('}'):raise
        value=json.loads(text+'}')
    if (set(value)!={'reasoning','draft_valid','customer_reply'}or type(value['draft_valid'])is not bool
            or not all(isinstance(value[k],str)and value[k].strip()for k in ('reasoning','customer_reply'))
            or any(marker in value['customer_reply']for marker in ('<think>','</think>','<tool_call>'))):raise ValueError('Invalid deterministic customer review')
    return value
