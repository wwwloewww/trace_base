import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.generation import greedy_decode


class SoftPromptTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8, max_position_embeddings=64)
        self.model = FrozenSoftPrompt(Qwen3ForCausalLM(config), 3, seed=17,
                                     special_token_ids=[0, 1], bos_token_id=1)
        self.ids = torch.tensor([[1, 5, 6, 7], [8, 9, 0, 0]])
        self.mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        self.labels = torch.tensor([[-100, -100, 6, 7], [-100, 9, -100, -100]])

    def test_only_prompt_updates_and_backbone_is_unchanged(self):
        before = {k: v.clone() for k, v in self.model.backbone.state_dict().items()}
        prompt_before = self.model.prompt.detach().clone()
        optimizer = torch.optim.AdamW([self.model.prompt], lr=.003)
        self.model.train()
        self.model(self.ids, self.mask, self.labels).loss.backward()
        self.assertEqual([n for n, p in self.model.named_parameters() if p.requires_grad], ['prompt'])
        self.assertTrue(torch.isfinite(self.model.prompt.grad).all())
        self.assertGreater(self.model.prompt.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(prompt_before, self.model.prompt))
        for name, value in self.model.backbone.state_dict().items():
            self.assertTrue(torch.equal(before[name], value), name)

    def test_nonreentrant_checkpoint_dispatch_preserves_gradients_and_eval_attention(self):
        self.model.train()
        reference_loss = self.model(self.ids, self.mask, self.labels).loss
        reference_loss.backward()
        reference_gradient = self.model.prompt.grad.clone()
        self.model.zero_grad(set_to_none=True)
        self.model.enable_gradient_checkpointing()
        layer = self.model.backbone.model.layers[0]
        self.assertTrue(layer.training)
        self.assertFalse(layer.self_attn.training)
        self.assertFalse(self.model.backbone.training)
        self.assertFalse(layer._gradient_checkpointing_func.keywords['use_reentrant'])
        with patch.object(layer, '_gradient_checkpointing_func', wraps=layer._gradient_checkpointing_func) as dispatch:
            actual_loss = self.model(self.ids, self.mask, self.labels).loss
            actual_loss.backward()
            self.assertGreater(dispatch.call_count, 0)
        torch.testing.assert_close(actual_loss, reference_loss, rtol=0, atol=0)
        torch.testing.assert_close(self.model.prompt.grad, reference_gradient, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in self.model.backbone.parameters()))
        self.model.eval()
        self.assertFalse(layer.training)
        self.model.train()
        self.assertTrue(layer.training)
        self.assertFalse(layer.self_attn.training)

    def test_masks_positions_and_save_reload(self):
        prepared = self.model.prepare(self.ids, self.mask, self.labels)
        self.assertEqual(prepared['labels'].tolist(), [
            [-100, -100, -100, -100, -100, 6, 7], [-100, -100, -100, -100, 9, -100, -100]])
        self.assertEqual(prepared['attention_mask'][1].tolist(), [1, 1, 1, 1, 1, 0, 0])
        self.assertEqual(prepared['position_ids'][0].tolist(), list(range(7)))
        expected = self.model(self.ids, self.mask).logits.detach()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'prompt.safetensors'
            self.model.save_prompt(path, 'tiny-qwen-fixture')
            with torch.no_grad():
                self.model.prompt.add_(1)
            self.model.load_prompt(path, 'tiny-qwen-fixture')
            torch.testing.assert_close(expected, self.model(self.ids, self.mask).logits, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'identity'):
                self.model.load_prompt(path, 'different-model')

    def test_cached_generation_matches_full_context_and_injects_once(self):
        ids = self.ids[:1]
        logits, sizes = [], []
        result = greedy_decode(self.model, ids, eos_token_ids=[], max_new_tokens=4,
            observer=lambda step, value, size: (logits.append(value.clone()), sizes.append(size)))
        self.assertEqual(sizes, [7, 8, 9, 10])
        with torch.no_grad():
            for step, cached in enumerate(logits):
                current = torch.cat((ids, ids.new_tensor([result['token_ids'][:step]])), dim=1)
                full = self.model(current, torch.ones_like(current)).logits[:, -1, :]
                torch.testing.assert_close(cached, full, atol=1e-6, rtol=1e-5)
        again = greedy_decode(self.model, ids, eos_token_ids=[], max_new_tokens=4)
        self.assertEqual(result, again)

    def test_prompt_disabled_matches_backbone_and_enforces_reservation(self):
        ids = self.ids[:1]
        plain = greedy_decode(self.model, ids, eos_token_ids=[], max_new_tokens=4, use_prompt=False)
        with torch.no_grad():
            current = ids
            for token in plain['token_ids']:
                expected = self.model.backbone(input_ids=current).logits[:, -1].argmax(-1).item()
                self.assertEqual(token, expected)
                current = torch.cat((current, current.new_tensor([[token]])), dim=1)
        with self.assertRaisesRegex(ValueError, 'reservation'):
            greedy_decode(self.model, ids, eos_token_ids=[], max_new_tokens=60)
        stop = greedy_decode(self.model, ids, eos_token_ids=[plain['token_ids'][0]],
                             max_new_tokens=4, use_prompt=False)
        self.assertEqual(stop['finish_reason'], 'stop')
        self.assertEqual(len(stop['token_ids']), 1)
