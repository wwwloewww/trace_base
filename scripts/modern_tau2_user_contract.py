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
