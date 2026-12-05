import tempfile
import unittest
from unittest.mock import patch

from transformers import Qwen3Config, Qwen3ForCausalLM

from trace_base.capacity_smoke import check_training_capacity
from trace_base.soft_prompt import FrozenSoftPrompt


class CapacitySmokeTests(unittest.TestCase):
    def test_fixture_checks_update_and_reload_without_claiming_gpu_capacity(self):
        backbone = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, max_position_embeddings=64))
        model = FrozenSoftPrompt(backbone, 3, seed=17)
        config = {'soft_prompt': {'max_sequence_length': 32, 'micro_batch_size': 1,
            'learning_rate': .003, 'weight_decay': 0., 'gradient_clip': 1.}}
        with tempfile.TemporaryDirectory() as directory:
            report = check_training_capacity(model, [4, 5, 6], config, directory, identity='cpu-fixture')
        self.assertEqual(report['sequence_positions'], 32)
        self.assertTrue(report['backbone_unchanged'])
        self.assertTrue(report['prompt_reload_exact'])
        self.assertGreater(report['gradient_norm'], 0)
        self.assertFalse(report['training_capacity_passed'])
        self.assertIsNone(report['cuda_memory'])

        progress = []
        with tempfile.TemporaryDirectory() as directory, patch.object(
                model, 'save_prompt', side_effect=PermissionError('fixture output failure')):
            with self.assertRaises(PermissionError):
                check_training_capacity(model, [4, 5, 6], config, directory,
                    identity='cpu-fixture', report_progress=progress.append)
        self.assertEqual(len(progress), 1)
        self.assertGreater(progress[0]['gradient_norm'], 0)
        self.assertTrue(progress[0]['backbone_unchanged'])
        self.assertFalse(progress[0]['prompt_reload_exact'])
        self.assertFalse(progress[0]['training_capacity_passed'])
        self.assertEqual(progress[0]['stage'], 'training_step_verified_reload_pending')
