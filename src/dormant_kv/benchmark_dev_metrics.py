"""Count diagnostics from fixed, already-generated BFCL dev trajectories."""
import json
import re

CATEGORIES=('Base','Long-Context','Missing Functions','Missing Parameters')
COUNTERS=('tasks','successes','assistant_generations','generated_tokens','thinking_generations',
    'unclosed_thinking_generations','truncated_generations','tasks_with_unclosed_thinking',
    'tasks_with_truncation','visible_tool_call_attempts','syntactically_valid_tool_calls',
    'executor_accepted_tool_calls','syntax_invalid_or_incomplete_tool_calls')
DEFINITIONS={
    'unit':'assistant generation, unless explicitly marked task or tool-call',
    'generated_tokens':'Full saved token_ids length, including thinking, action and EOS; no retokenization',
    'unclosed_thinking':'Runtime think_closed=False in thinking mode, or an explicit unmatched <think>',
    'truncated':'Saved runtime truncated flag (generation reached its configured 1024-token cap)',
    'tool_syntax':'Visible post-think <tool_call> attempts; complete JSON object, identifier name, dict arguments and identifier argument keys',
    'executor_acceptance':'Saved accepted calls / visible tool-call attempts; also requires an available function name and whole-generation parser acceptance',
    'no_tool_calls':'Tool-call rates are null when there are zero visible attempts',
    'context':'All diagnostic computation is post hoc; no new generation, scoring, training, or test access',
}


def episode_counts(episode):
    if type(episode.get('success'))is not bool or not episode.get('steps'):raise ValueError('Missing BFCL trajectory outcomes')
    result={key:0 for key in COUNTERS};result['tasks']=1;result['successes']=int(episode['success'])
    for step in episode['steps']:
        for key in ('thinking','think_closed','truncated'):
            if type(step.get(key))is not bool:raise ValueError('Missing original generation diagnostics')
        if not step['thinking']:raise ValueError('The frozen BFCL dev matrix requires thinking mode')
        tokens=step.get('token_ids')
        if not isinstance(tokens,list)or not tokens:raise ValueError('Missing complete saved generated token IDs')
        text=step['text'];unfinished=(not step['think_closed']or '<think>'in text and '</think>'not in text)
        result['assistant_generations']+=1;result['generated_tokens']+=len(tokens)
        result['thinking_generations']+=1;result['unclosed_thinking_generations']+=int(unfinished)
        result['truncated_generations']+=int(step['truncated'])
        visible=''if unfinished else text.split('</think>')[-1]
        attempts=visible.count('<tool_call>');valid=0
        for block in re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',visible,re.S):
            try:
                call=json.loads(block);name=call['name'];arguments=call['arguments']
                accepted=(isinstance(name,str)and name.isidentifier()and isinstance(arguments,dict)
                    and all(isinstance(k,str)and k.isidentifier()for k in arguments))
            except (ValueError,KeyError,TypeError):accepted=False
            valid+=int(accepted)
        executed=len(step['calls'])
        if not 0<=executed<=valid<=attempts:raise ValueError('Stored executor calls contradict visible syntax')
        result['visible_tool_call_attempts']+=attempts;result['syntactically_valid_tool_calls']+=valid
        result['executor_accepted_tool_calls']+=executed
        result['syntax_invalid_or_incomplete_tool_calls']+=attempts-valid
    result['tasks_with_unclosed_thinking']=int(result['unclosed_thinking_generations']>0)
    result['tasks_with_truncation']=int(result['truncated_generations']>0)
    return result


def summarize(rows):
    counts={key:sum(row['counts'][key]for row in rows)for key in COUNTERS}
    def ratio(a,b):return counts[a]/counts[b]if counts[b]else None
    counts.update(success_rate=ratio('successes','tasks'),
        tool_syntax_valid_rate=ratio('syntactically_valid_tool_calls','visible_tool_call_attempts'),
        executor_acceptance_rate=ratio('executor_accepted_tool_calls','visible_tool_call_attempts'),
        unclosed_thinking_generation_rate=ratio('unclosed_thinking_generations','thinking_generations'),
        truncated_generation_rate=ratio('truncated_generations','assistant_generations'),
        unclosed_thinking_task_rate=ratio('tasks_with_unclosed_thinking','tasks'),
        truncated_task_rate=ratio('tasks_with_truncation','tasks'),
        mean_generated_tokens_per_generation=ratio('generated_tokens','assistant_generations'),
        mean_generated_tokens_per_task=ratio('generated_tokens','tasks'))
    return counts
