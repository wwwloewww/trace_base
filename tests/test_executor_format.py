import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from trace_base.executor_format import FormatCheckedExecutor
from trace_base.storage import Store
from trace_base.cli import load_config

class FormatTests(unittest.TestCase):
    def test_bounded_correction_keeps_original_and_does_not_deliver_draft(self):
        mixed={'choices':[{'message':{'content':'Checking.', 'tool_calls':[{'id':'x','function':{'name':'lookup','arguments':'{}'}}]}}]}
        valid={'choices':[{'message':{'content':'', 'tool_calls':mixed['choices'][0]['message']['tool_calls']}}]}
        messages=[{'role':'system','content':'Follow policy.'},{'role':'user','content':'Help.'}]
        for second in (valid, mixed):
            with tempfile.TemporaryDirectory() as d:
                store=Store(Path(d)/'db',load_config('configs/pilot.toml'),True)
                try:
                    provider=SimpleNamespace(model='fixture',mock=True,default_input_token_limit=64000,
                        complete=Mock(side_effect=[mixed,second]))
                    wrapped=FormatCheckedExecutor(provider,store)
                    self.assertIs(wrapped.complete('r',messages,[]),second)
                    self.assertEqual(provider.complete.call_count,2)
                    self.assertEqual(messages[0]['content'],'Follow policy.')
                    self.assertEqual(mixed['choices'][0]['message']['content'],'Checking.')
                    self.assertEqual(provider.complete.call_args.args[0],'r:format-correction')
                    self.assertFalse(store.stage('format:r')['environment_actions_executed'])
                finally:store.db.close()
