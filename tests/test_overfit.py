import copy
import tempfile
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from trace_base.overfit import diagnostic_samples, run_overfit
from trace_base.soft_prompt import FrozenSoftPrompt


class OverfitTests(unittest.TestCase):
    def test_four_trajectory_check_and_replay(self):
        torch.manual_seed(3)
        model = FrozenSoftPrompt(Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=64)), 3, seed=17, special_token_ids=[0, 1], bos_token_id=1)
        dataset = {'mock': True, 'accepted': [{'trajectory_hash': str(i)} for i in range(4)],
                   'length_admission': {'protocol_revision_required': False},
                   'rejected': [], 'samples': [{'trajectory_hash': str(i),
                    'input_ids': [1, 4 + i, 5, 6], 'attention_mask': [1, 1, 1, 1],
                    'labels': [-100, -100, 5, 6]} for i in range(4)]}
        config = {'global_batch_size': 16, 'micro_batch_size': 1,
                  'max_sequence_length': 64, 'learning_rate': .003, 'weight_decay': 0.,
                  'warmup_ratio': .05, 'min_lr_ratio': .1, 'gradient_clip': 1.}
        self.assertEqual(len(diagnostic_samples(dataset, 16)), 16)
        blocked = copy.deepcopy(dataset)
        blocked['length_admission']['protocol_revision_required'] = True
        with self.assertRaisesRegex(ValueError, 'protocol requires revision'):
            diagnostic_samples(blocked, 16)
        bad = copy.deepcopy(dataset)
        bad['accepted'][3] = bad['accepted'][0]
        with self.assertRaisesRegex(ValueError, 'four distinct'):
            diagnostic_samples(bad, 16)
        with tempfile.TemporaryDirectory() as directory:
            result = run_overfit(copy.deepcopy(model), dataset, config, directory,
                                 identity={'test': True}, steps=2)
            replay = run_overfit(copy.deepcopy(model), dataset, config, directory,
                                 identity={'test': True}, steps=2)
        self.assertEqual(result, replay)
        self.assertEqual(result['before']['supervised_tokens'], 8)
        self.assertEqual(result['after']['supervised_tokens'], 8)
        self.assertEqual(result['training']['step'], 2)
        self.assertTrue(result['training_loss_decreased'])
        self.assertFalse(result['module_registered'])
        self.assertEqual(result['repeated_turns'], 12)
        with self.assertRaisesRegex(ValueError, 'at most 100'):
            run_overfit(model, dataset, config, 'unused', identity={}, steps=101)
