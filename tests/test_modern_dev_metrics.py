import copy
from dormant_kv.benchmark_dev_metrics import episode_counts,summarize


def test_thinking_and_action_diagnostics_keep_distinct_denominators():
    step={'thinking':True,'think_closed':True,'truncated':False,'token_ids':[1]*10,
        'text':'thought <tool_call>mention</tool_call></think><tool_call>{"name":"take","arguments":{"x":1}}</tool_call>',
        'calls':[{'name':'take'}]}
    broken=copy.deepcopy(step);broken.update(think_closed=False,truncated=True,text='<think><tool_call>not an action',calls=[],token_ids=[1]*20)
    malformed=copy.deepcopy(step);malformed.update(text='</think><tool_call>bad json</tool_call><tool_call>{"name":"unknown","arguments":{}}</tool_call>',calls=[],token_ids=[1]*6)
    c=episode_counts({'success':False,'steps':[step,broken,malformed]})
    assert c['visible_tool_call_attempts']==3 and c['syntactically_valid_tool_calls']==2 and c['executor_accepted_tool_calls']==1
    s=summarize([{'counts':c}]);assert s['unclosed_thinking_generation_rate']==1/3 and s['truncated_generation_rate']==1/3
    assert s['mean_generated_tokens_per_generation']==12 and s['mean_generated_tokens_per_task']==36
    assert s['tasks_with_unclosed_thinking']==1 and s['tasks_with_truncation']==1


def test_no_tool_response_has_null_call_rate_instead_of_false_perfection():
    step={'thinking':True,'think_closed':True,'truncated':False,'token_ids':[1],
        'text':'</think>Please clarify.','calls':[]}
    c=episode_counts({'success':True,'steps':[step]});r=summarize([{'counts':c}])
    assert r['tool_syntax_valid_rate']is None and r['executor_acceptance_rate']is None and r['success_rate']==1
