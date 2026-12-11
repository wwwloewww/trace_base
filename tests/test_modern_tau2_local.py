import json
import pytest
from trace_base.tau2_local_protocol import train_projection,parse_qwen_action,canonical_episode


def test_projection_never_decodes_nontrain_body():
    # A syntactically opaque unselected body is never deserialized.
    text='[{"id":"test","nested":{"id":"train","secret":INVALID}}, {"id":"train","value":"ok"}]'
    assert train_projection(text,['train'])==[{'id':'train','value':'ok'}]


def test_action_closed_thought_and_ambiguous_rejected():
    x=parse_qwen_action('<think>private</think><tool_call>{"name":"get","arguments":{"x":1}}</tool_call>',True)
    assert 'private'not in json.dumps(x)
    with pytest.raises(ValueError):parse_qwen_action('<think>private',True)
    with pytest.raises(ValueError):parse_qwen_action('hello<tool_call>{"name":"get","arguments":{}}</tool_call>')


def test_canonical_tool_ids_not_episode_dependent():
    def value(identity):
        messages=[{'role':'assistant','content':'','tool_calls':[{'id':identity,'function':{'name':'get','arguments':'{}'}}]},
                  {'role':'tool','tool_call_id':identity,'content':'ok'}]
        return canonical_episode(messages,[{'token_ids':[1,2]}],'user_stop',1.)
    assert value('repeat1')==value('repeat2')
