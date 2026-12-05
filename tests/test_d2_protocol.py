import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from trace_base.frozen_opening import FrozenOpening
from trace_base.cli import load_config
from trace_base.student_protocol import inference_options, inference_identity
from trace_base.reasoning_policy import role_options

class D2Tests(unittest.TestCase):
    def test_opening_shared_between_arms_but_later_turns_are_live(self):
        provider = SimpleNamespace(model='qwen3.8-flash', mock=True, complete=Mock(return_value={
            'choices':[{'message':{'role':'assistant','content':'Exchange my keyboard.'}}]}))
        with tempfile.TemporaryDirectory() as root:
            a=FrozenOpening(provider, root)
            messages=[{'role':'user','content':'Hi! How can I help you today?'}]
            first=a.complete('diag-d2-1-t0-s101:user:0',messages)
            self.assertEqual(first,a.complete('diag-d2-5-t0-s101:user:0',messages))
            self.assertEqual(provider.complete.call_count,1)
            a.complete('diag-d2-5-t0-s101:user:1',messages)
            self.assertEqual(provider.complete.call_count,2)
            with self.assertRaisesRegex(ValueError,'input differs'):
                a.complete('diag-d2-2-t0-s101:user:0',[{'role':'user','content':'Changed'}])
    def test_all_four_arms_lock_simulator_judge_and_decoding(self):
        for arm in (1,2,4,5):
            c=load_config(f'configs/diag-d2-{arm}.toml');o=inference_options(c)
            self.assertEqual(o['max_new_tokens'],4096 if arm in (4,5) else 1024)
            self.assertEqual(o['sampling'] is not None,arm in (4,5))
            self.assertEqual(o['text_package'] is not None,arm in (2,5))
            self.assertFalse(role_options(c,'user_simulator')['enable_thinking'])
            self.assertEqual(role_options(c,'judge')['reasoning_effort'],'xhigh')
        c=load_config('configs/diag-d2-4.toml');c['student'].pop('sampling')
        with self.assertRaises(ValueError):inference_options(c)
