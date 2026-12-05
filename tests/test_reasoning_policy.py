import unittest
from trace_base.reasoning_policy import role_options
from trace_base.cli import load_config

class ReasoningPolicyTests(unittest.TestCase):
    def test_s2_qwen4_simulator_is_non_thinking_but_judge_is_xhigh(self):
        c = load_config('configs/diag-d1-s2.toml')
        self.assertEqual(c['api']['user_simulator'], 'qwen4-max')
        self.assertEqual(role_options(c, 'user_simulator'),
                         {'enable_thinking':False, 'reasoning_effort':None})
        self.assertEqual(role_options(c, 'judge'),
                         {'enable_thinking':True, 'reasoning_effort':'xhigh'})

    def test_d1_changes_only_simulator(self):
        c = {'api': {'reasoning_policy': 'highest_v1', 'user_simulator': 'qwen3.8-flash',
                     'judge': 'qwen4-max', 'executor_b': 'qwen4-max'},
             'diagnostic': {'stage': 'D1', 'simulator_mode': 'S1'}}
        self.assertEqual(role_options(c, 'user_simulator'),
                         {'enable_thinking': False, 'reasoning_effort': None})
        for role in ('judge', 'executor_b'):
            self.assertEqual(role_options(c, role),
                             {'enable_thinking': True, 'reasoning_effort': 'xhigh'})
        c['diagnostic']['simulator_mode'] = 'S0'
        self.assertEqual(role_options(c, 'user_simulator'),
                         {'enable_thinking': True, 'reasoning_effort': 'max'})

    def test_d1_rejects_mixed_judge(self):
        c = {'api': {'reasoning_policy': 'highest_v1', 'user_simulator': 'qwen3.8-flash',
                     'judge': 'qwen3.8-max-0902'},
             'diagnostic': {'stage': 'D1', 'simulator_mode': 'S1'}}
        with self.assertRaises(ValueError):
            role_options(c, 'user_simulator')

    def test_new_development_config_uses_qwen4_xhigh_and_thinking_simulator(self):
        c = load_config('configs/eval_model_context_kimi_cspd_16k_prompt-highest.toml')
        self.assertEqual(c['api']['judge'], 'qwen4-max')
        self.assertEqual(role_options(c, 'judge'), {'enable_thinking': True, 'reasoning_effort': 'xhigh'})
        self.assertEqual(role_options(c, 'user_simulator'), {'enable_thinking': True, 'reasoning_effort': 'max'})
        self.assertEqual(c['evaluation']['prompt_training_api']['judge'], 'qwen3.8-max-0902')
