import unittest
from transformers import Qwen3Config, Qwen3ForCausalLM
from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.inference_smoke import check_inference_capacity


class InferenceCapacityTests(unittest.TestCase):
    def test_both_paths_fill_reservation_without_claiming_gpu_success(self):
        model = FrozenSoftPrompt(Qwen3ForCausalLM(Qwen3Config(vocab_size=32,
            hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=64)), 3, seed=17)
        progress = []
        result = check_inference_capacity(model, [4, 5, 6], max_length=32,
                                          max_new_tokens=4, report_progress=progress.append)
        self.assertFalse(result['inference_capacity_passed'])
        self.assertEqual([r['use_prompt'] for r in result['inference_cases']], [False, True])
        for row in result['inference_cases']:
            self.assertEqual(row['input_positions'] + row['generated_tokens'], 32)
            self.assertGreater(row['time_to_first_token_seconds'], 0)
            self.assertIsNone(row['cuda_memory'])
        self.assertEqual(len(progress), 2)
        self.assertTrue(all(not p['inference_capacity_passed'] for p in progress))
