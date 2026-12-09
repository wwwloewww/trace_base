"""Local BFCL multi-turn execution with the pinned official state checker."""
import copy
import datetime
import importlib
import json
import os
import re
import types


class FixedDateTime(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        value = cls(2024, 9, 1, 10, 30)
        return value if tz is None else value.replace(tzinfo=datetime.timezone.utc).astimezone(tz)

    @classmethod
    def today(cls):
        return cls.now()


def reset_runtime():
    """Drop only official per-episode instances and freeze their wall clock."""
    from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
    for key in list(vars(multi_turn_utils)):
        if key.endswith('_instance'):
            delattr(multi_turn_utils, key)
    for name in ('GorillaFileSystem', 'TravelAPI', 'TradingBot'):
        module = importlib.import_module(CLASS_FILE_PATH_MAPPING[name])
        if name == 'GorillaFileSystem':
            module.datetime = types.SimpleNamespace(**{**vars(datetime), 'datetime': FixedDateTime})
        else:
            module.datetime = FixedDateTime


def official_grade(task, answer, decoded):
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as checker_module
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker, multi_turn_irrelevance_checker)
    reset_runtime()
    ground = answer['ground_truth']
    if len(decoded) != len(ground):
        return {'valid': False, 'error_type': 'incomplete_turns'}
    # Expose only the first failing turn as train feedback, never expected
    # actions/states. The official grading decision and checks are unchanged.
    nonempty=iter(i for i,calls in enumerate(ground) if calls)
    original=checker_module.state_checker
    def tracked_state(*args,**kwargs):
        turn=next(nonempty);result=original(*args,**kwargs)
        return result if result['valid'] else {**result,'failure_turn':turn}
    checker_module.state_checker=tracked_state
    try:
        result = multi_turn_checker(decoded, ground, copy.deepcopy(task),
                                    task['id'].rsplit('_', 1)[0], 'modern_grade')
    finally:checker_module.state_checker=original
    if result['valid']:
        result = multi_turn_irrelevance_checker(decoded, ground)
    if not result['valid'] and 'failure_turn' not in result:
        match=re.search(r'turn\s+(\d+)',result.get('error_message',''))
        if match:result={**result,'failure_turn':int(match.group(1))}
    return result


def serializable_details(value):
    """Preserve official failure objects without unstable address repr/cycles."""
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if isinstance(value,dict):return {str(k):serializable_details(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serializable_details(v) for v in value]
    if isinstance(value,set):return sorted((serializable_details(v) for v in value),key=repr)
    if hasattr(value,'__dict__'):
        return {'object_type':type(value).__name__,'attributes':{
            k:(getattr(v,'name',None) if k=='parent' else serializable_details(v))
            for k,v in vars(value).items() if not k.startswith('_')}}
    return {'object_type':type(value).__name__,'value':str(value)}


def tool_schemas(task):
    # Official loader takes a POSIX flock even for immutable documentation.
    # Jindo does not support flock; read the pinned files directly and retain
    # the official schema population/holdout semantics without shared writes.
    from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
    from bfcl_eval.constants.eval_config import MULTI_TURN_FUNC_DOC_PATH
    offline={'GorillaFileSystem','MathAPI','MessageAPI','TwitterAPI','TicketAPI',
             'TradingBot','TravelAPI','VehicleControlAPI'}
    if not set(task['involved_classes'])<=offline:
        raise ValueError('Only the five offline multi-turn categories are authorized')
    entry=copy.deepcopy(task);entry['function']=[]
    for collection in entry['involved_classes']:
        path=MULTI_TURN_FUNC_DOC_PATH/MULTI_TURN_FUNC_DOC_FILE_MAPPING[collection]
        entry['function'].extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    for turn,names in list(entry.get('missed_function',{}).items()):
        entry['missed_function'][turn]=[]
        for name in names:
            for index,doc in enumerate(entry['function']):
                if doc['name']==name:
                    entry['missed_function'][turn].append(entry['function'].pop(index));break
            # Match the upstream population helper: absent names are ignored.
    return entry


def openai_tools(functions):
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    def convert(value):
        if isinstance(value, list): return [convert(x) for x in value]
        if not isinstance(value, dict): return value
        return {k: GORILLA_TO_OPENAPI.get(v, v) if k == 'type' and isinstance(v, str)
                else convert(v) for k,v in value.items()}
    return [{'type': 'function', 'function': convert(fn)} for fn in functions]


def parse_calls(text, allowed_names):
    """Convert JSON literals to safe official calls; never eval model text."""
    visible = text.split('</think>')[-1]
    blocks = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', visible, re.S)
    attempts = visible.count('<tool_call>')
    if attempts != len(blocks): raise ValueError('Incomplete tool call')
    result = []
    for block in blocks:
        call = json.loads(block)
        name, arguments = call['name'], call['arguments']
        if (not isinstance(name, str) or not name.isidentifier() or name not in allowed_names
                or not isinstance(arguments, dict) or any(not k.isidentifier() for k in arguments)):
            raise ValueError('Invalid tool name or arguments')
        result.append({'name': name, 'arguments': arguments,
                       'official_call': name + '(' + ', '.join(f'{k}={v!r}' for k,v in arguments.items()) + ')'})
    return result


def visible_reply(text):
    """History contains reply text, while raw completion retains EOS for loss."""
    if '<think>' in text and '</think>' not in text:return ''
    visible=text.split('</think>')[-1]
    return re.sub(r'(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$','',visible).strip()


def run_episode(task, answer, policy, *, seed=17, prefix_steps=None, reflection=None):
    from bfcl_eval.constants.default_prompts import DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
    reset_runtime()
    entry = tool_schemas(task)
    functions = entry['function']
    messages = [{'role': 'system', 'content': 'Use the supplied tools to fulfill the user requests. '
                 'Ask for clarification when required information is missing. Do not invent functions or arguments.'}]
    prefix_steps = prefix_steps or []
    decoded = []; steps = []; attempts = legal = 0; forced_quit = False
    for turn, user_messages in enumerate(entry['question']):
        if str(turn) in entry.get('missed_function', {}):
            functions.extend(entry['missed_function'][str(turn)])
            user_messages = [{'role': 'user', 'content': DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC}]
        messages.extend(copy.deepcopy(user_messages)); current = []
        for step in range(21):
            index=len(steps);replayed=index<len(prefix_steps)
            teacher_messages=copy.deepcopy(messages)
            trigger=bool(reflection is not None and index==len(prefix_steps))
            if replayed:
                previous=prefix_steps[index]
                if previous['turn']!=turn or previous['step']!=step or previous['messages']!=messages:
                    raise ValueError('Rollback prefix did not reproduce the exact visible state')
                generated={k:copy.deepcopy(previous[k]) for k in
                           ('text','token_ids','prompt_token_ids','truncated','thinking','think_closed') if k in previous}
                if previous.get('trigger'):
                    teacher_messages=copy.deepcopy(previous['teacher_messages']);trigger=True
            else:
                if trigger:
                    teacher_messages[0]['content']+='\nCounterfactual experience for this action only:\n'+reflection
                generated = policy.generate(teacher_messages, openai_tools(functions), seed=seed)
            text = generated['text']; attempts += text.count('<tool_call>')
            unfinished=(generated.get('thinking') and not generated.get('think_closed',False)
                        or '<think>' in text and '</think>' not in text)
            try:
                if unfinished:raise ValueError('Unfinished thinking cannot execute tools')
                calls = parse_calls(text, {x['name'] for x in functions})
                legal += len(calls)
                parse_error = None
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                calls = []; parse_error = type(error).__name__
            steps.append({'turn': turn, 'step': step, 'messages': copy.deepcopy(messages),
                          'tools': openai_tools(functions), **generated,
                          'calls': calls, 'parse_error': parse_error,'replayed':replayed,
                          'trigger':trigger,'teacher_messages':teacher_messages})
            if not calls:
                messages.append({'role': 'assistant', 'content': '' if unfinished else visible_reply(text)})
                if unfinished:forced_quit=True
                break
            current.append([call['official_call'] for call in calls])
            results, _ = execute_multi_turn_func_call(current[-1], entry.get('initial_config', {}),
                entry['involved_classes'], 'modern_rollout', entry['id'],
                long_context=any(x in entry['id'] for x in ('long_context', 'composite')))
            steps[-1]['execution_results']=results
            messages.append({'role': 'assistant', 'content': '', 'tool_calls': [
                {'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}}
                for c in calls]})
            for result in results: messages.append({'role': 'tool', 'content': result})
            if step == 20: forced_quit = True
        decoded.append(current)
        if forced_quit: break
    grade = official_grade(task, answer, decoded)
    return {'task_id': task['id'], 'success': bool(grade['valid'] and not forced_quit),
            'grade': grade, 'decoded': decoded, 'steps': steps,
            'tool_call_attempts': attempts, 'legal_tool_calls': legal, 'forced_quit': forced_quit}
