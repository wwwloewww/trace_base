import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from trace_base.structured_executor import StructuredExecutor
from trace_base.cli import load_config
from trace_base.storage import Store

class StructuredTests(unittest.TestCase):
    def test_exclusive_actions_preserve_arguments_and_reject_mixed_or_unknown(self):
        fixtures=[({'kind':'message','content':'Hello.'},True),
                  ([{'kind':'message','content':'Hello.'}],True),
                  ([{'kind':'message','content':'Hello.'},{'kind':'message','content':'Extra.'}],False),
                  ([{'name':'lookup','arguments':{'id':'X'}},{'name':'lookup','arguments':{'id':'Y'}}],True),
                  ([{'name':'lookup','arguments':{'id':'X'}},{'content':'Extra.'}],False),
                  ({'kind':'tools','calls':[{'name':'lookup','arguments':{'id':'X'}}]},True),
                  ({'kind':'tools','content':'Checking','calls':[]},False),
                  ({'kind':'tools','calls':[{'name':'unknown','arguments':{}}]},False),
                  ({'kind':'tools','calls':[]},False)]
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d)/'db',load_config('configs/pilot.toml'),True)
            try:
                for i,(obj,valid) in enumerate(fixtures):
                    raw={'choices':[{'message':{'role':'assistant','content':json.dumps(obj)}}]}
                    provider=SimpleNamespace(model='fixture',mock=True,default_input_token_limit=64000,
                        complete=Mock(return_value=raw))
                    executor=StructuredExecutor(provider,store)
                    messages=[{'role':'system','content':'Policy.'}]
                    tools=[{'type':'function','function':{'name':'lookup','parameters':{'type':'object'}}}]
                    if valid:
                        result=executor.complete(str(i),messages,tools)['choices'][0]['message']
                        if (isinstance(obj,dict) and obj['kind']=='tools') or (isinstance(obj,list) and 'name' in obj[0]):
                            self.assertEqual(result['content'],'')
                            self.assertEqual(json.loads(result['tool_calls'][0]['function']['arguments']),{'id':'X'})
                            if isinstance(obj,list):
                                self.assertEqual(len(result['tool_calls']),2)
                                self.assertEqual(json.loads(result['tool_calls'][1]['function']['arguments']),{'id':'Y'})
                        else:self.assertEqual(result['content'],'Hello.')
                        self.assertIsNotNone(store.stage('action_transport:'+str(i)))
                    else:
                        with self.assertRaises(ValueError):executor.complete(str(i),messages,tools)
                        self.assertIsNone(store.stage('action_transport:'+str(i)))
                    self.assertEqual(messages[0]['content'],'Policy.')
                    self.assertEqual(raw['choices'][0]['message']['content'],json.dumps(obj))
                    self.assertIsNone(provider.complete.call_args.args[2])
                    self.assertEqual(provider.complete.call_args.kwargs['response_format'],{'type':'json_object'})
            finally:store.db.close()
