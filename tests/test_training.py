import copy
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.training import PromptTrainer


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        torch.manual_seed(3)
        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8, max_position_embeddings=64)
        self.model = FrozenSoftPrompt(Qwen3ForCausalLM(config), 3, seed=17, special_token_ids=[0, 1], bos_token_id=1)
        self.samples = [
            {'input_ids': [1, 4, 5, 6], 'attention_mask': [1, 1, 1, 1], 'labels': [-100, -100, 5, 6]},
            {'input_ids': [1, 8, 9, 0], 'attention_mask': [1, 1, 1, 0], 'labels': [-100, -100, 9, -100]}]
        self.config = {'global_batch_size': 2, 'micro_batch_size': 1, 'max_steps': 4, 'max_epochs': 4,
                       'max_sequence_length': 64, 'learning_rate': .003, 'weight_decay': 0.,
                       'warmup_ratio': .25, 'min_lr_ratio': .1, 'gradient_clip': 1.}

    def trainer(self, model, name, samples=None):
        return PromptTrainer(model, samples or self.samples, self.config, Path(self.tmp.name) / name,
                             identity={'model': 'tiny-fixture'}, seed=17)

    def test_step_checkpoint_resume_matches_continuous_training(self):
        full_model, partial_model, resumed_model = [copy.deepcopy(self.model) for _ in range(3)]
        full = self.trainer(full_model, 'full').run()
        partial = self.trainer(partial_model, 'resume').run(stop_after=2)
        self.assertFalse(partial['complete'])
        resumed = self.trainer(resumed_model, 'resume').run()
        self.assertEqual(full, resumed)
        torch.testing.assert_close(full_model.prompt, resumed_model.prompt, atol=0, rtol=0)
        self.assertTrue(resumed['complete'])
        changed = copy.deepcopy(self.samples)
        changed[0]['labels'][2] = -100
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.trainer(copy.deepcopy(self.model), 'resume', changed).run()

    def test_accumulation_matches_full_batch_token_mean(self):
        batched = copy.deepcopy(self.model)
        optimizer = torch.optim.AdamW([batched.prompt], lr=.003, weight_decay=0.)
        ids = torch.tensor([s['input_ids'] for s in self.samples])
        mask = torch.tensor([s['attention_mask'] for s in self.samples])
        labels = torch.tensor([s['labels'] for s in self.samples])
        loss = batched(ids, mask, labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([batched.prompt], 1.)
        optimizer.step()
        result = self.trainer(self.model, 'accumulate').run(stop_after=1)
        self.assertEqual(result['history'][0]['supervised_tokens'], 3)
        self.assertAlmostEqual(result['history'][0]['loss'], loss.item(), places=6)
        torch.testing.assert_close(self.model.prompt, batched.prompt, atol=1e-7, rtol=1e-5)

    def test_microbatch_two_matches_accumulated_one_with_variable_lengths(self):
        samples = copy.deepcopy(self.samples)
        samples[1]['input_ids'] = samples[1]['input_ids'][:3]
        samples[1]['labels'] = samples[1]['labels'][:3]
        samples[1]['attention_mask'] = samples[1]['attention_mask'][:3]
        a, b = copy.deepcopy(self.model), copy.deepcopy(self.model)
        first = self.trainer(a, 'one', samples).run(stop_after=1)
        self.config['micro_batch_size'] = 2
        second = self.trainer(b, 'two', samples).run(stop_after=1)
        self.assertEqual(first['history'][0]['sample_indices'], second['history'][0]['sample_indices'])
        self.assertEqual(first['history'][0]['supervised_tokens'], second['history'][0]['supervised_tokens'])
        self.assertAlmostEqual(first['history'][0]['loss'], second['history'][0]['loss'], places=6)
        torch.testing.assert_close(a.prompt, b.prompt, atol=1e-7, rtol=1e-5)
