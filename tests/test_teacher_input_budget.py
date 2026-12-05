import tempfile
import unittest
from pathlib import Path
from trace_base.cli import load_config
from trace_base.storage import Store

class TeacherInputBudgetTests(unittest.TestCase):
    def test_only_authorized_input_limits_are_removed_and_usage_is_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            config=load_config('configs/pilot_16k.toml')
            store=Store(Path(directory)/'ledger.sqlite',config,False)
            try:
                amount=config['budget']['input_tokens']+1
                with self.assertRaisesRegex(ValueError,'budget exceeded: input_tokens'):
                    store.reserve('before','candidates',{'input_tokens':amount})
                store.save_stage('budget:teacher_input_unlimited',{
                    'input_tokens_limit':None,'phases':['diagnosis','candidates']})
                store.reserve('after','candidates',{'input_tokens':amount})
                store.settle('after',{'input_tokens':amount})
                self.assertEqual(store.usage()['charged_or_reserved']['input_tokens'],amount)
                with self.assertRaisesRegex(ValueError,'budget exceeded: api_calls'):
                    store.reserve('calls','candidates',{'api_calls':config['budget']['api_calls']+1})
                with self.assertRaisesRegex(ValueError,'budget exceeded: input_tokens'):
                    store.reserve('other','smoke',{'input_tokens':1})
            finally: store.db.close()

    def test_output_override_preserves_accounting_and_other_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config('configs/pilot_16k_kimi.toml')
            store = Store(Path(directory)/'ledger.sqlite', config, False)
            try:
                amount = config['budget']['output_tokens'] + 1
                with self.assertRaisesRegex(ValueError, 'budget exceeded: output_tokens'):
                    store.reserve('before', 'diagnosis', {'output_tokens': amount})
                store.save_stage('budget:teacher_output_unlimited', {
                    'output_tokens_limit': None, 'phases': ['diagnosis', 'candidates']})
                store.reserve('after', 'diagnosis', {'output_tokens': amount})
                store.settle('after', {'output_tokens': amount})
                self.assertEqual(store.usage()['charged_or_reserved']['output_tokens'], amount)
                with self.assertRaisesRegex(ValueError, 'budget exceeded: output_tokens'):
                    store.reserve('other', 'smoke', {'output_tokens': 1})
                with self.assertRaisesRegex(ValueError, 'budget exceeded: api_calls'):
                    store.reserve('calls', 'diagnosis', {'api_calls': config['budget']['api_calls']+1})
            finally:
                store.db.close()
