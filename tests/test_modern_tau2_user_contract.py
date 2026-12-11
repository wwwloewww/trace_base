import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from modern_tau2_user_contract import audit_payload,review_messages,parse_review


def test_reviewer_only_gets_customer_visible_history():
    wire=[{'role':'system','content':'scenario'},{'role':'user','content':'agent speech'},
          {'role':'assistant','content':'customer speech'}]
    messages=review_messages(wire,'draft')
    import json
    rows=json.loads(messages[1]['content'])['customer_visible_conversation']
    assert [r['speaker']for r in rows]==['agent','customer']
    with pytest.raises(ValueError):review_messages(wire+[{'role':'tool','content':'hidden'}],'draft')


def test_served_review_rejects_exposed_thoughts_or_tools():
    with pytest.raises(ValueError):parse_review('{"reasoning":"ok","draft_valid":false,"customer_reply":"<think>private</think>"}')
    result=parse_review('{"reasoning":"ok","draft_valid":true,"customer_reply":"###STOP###"}')
    assert result['customer_reply']=='###STOP###'


def test_auditor_cannot_confuse_openai_roles_with_customer_roles():
    p=audit_payload('scenario',[{'role':'assistant','content':'agent'},
                               {'role':'user','content':'customer'},{'role':'tool','content':'hidden'}])
    assert [r['speaker']for r in p['transcript']]==['service_agent','customer','hidden_tool']


def test_eof_repair_only_adds_outer_object_delimiter():
    text='{"reasoning":"ok","draft_valid":true,"customer_reply":"hello"'
    assert parse_review(text)['customer_reply']=='hello'
    for malformed in [text[:-1],'{"reasoning": broken}',text+' garbage']:
        with pytest.raises(ValueError):parse_review(malformed)
