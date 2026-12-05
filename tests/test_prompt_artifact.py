import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from trace_base.prompt_artifact import load_candidate_prompt, describe_candidate_prompt
from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.storage import digest
from trace_base.student_assets import sha256_file


class PromptArtifactTests(unittest.TestCase):
    def test_loads_saved_prompt_and_rejects_mismatched_or_incomplete_artifact(self):
        model = FrozenSoftPrompt(Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8)),
            3, seed=17, special_token_ids=[0, 1], bos_token_id=1)
        config, weights = {'student': 'fixture', 'soft_prompt': {'length': 3, 'embedding_dimension': 16}}, {'weights': 'fixture'}
        identity = {'dataset_hash': 'data', 'package_hash': 'package',
                    'config_hash': digest(config), 'weights_hash': digest(weights),
                    'seed': 17, 'kind': 'candidate_prompt_not_registered_module'}
        artifact = digest({**identity, 'training_identity': 'training'})
        expected = model.prompt.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            prompt, report_path = Path(directory)/'prompt.safetensors', Path(directory)/'training-report.json'
            model.save_prompt(prompt, artifact)
            report = {**identity, 'artifact_identity': artifact,
                      'training': {'identity': 'training', 'complete': True},
                      'prompt_sha256': sha256_file(prompt)}
            report_path.write_text(json.dumps(report))
            descriptor = describe_candidate_prompt(directory, config, weights)
            self.assertEqual(descriptor['artifact_id'], artifact)
            import hashlib
            self.assertEqual(descriptor['tensor_sha256'], hashlib.sha256(expected.numpy().tobytes()).hexdigest())
            self.assertEqual(descriptor['files']['prompt.safetensors']['sha256'], report['prompt_sha256'])
            with torch.no_grad():
                model.prompt.zero_()
            self.assertEqual(load_candidate_prompt(model, prompt, report_path, config, weights), artifact)
            torch.testing.assert_close(model.prompt, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'student/config'):
                load_candidate_prompt(model, prompt, report_path, config, {'weights': 'other'})
            report['training']['complete'] = False
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'completed training'):
                load_candidate_prompt(model, prompt, report_path, config, weights)
            report['training']['complete'] = True
            report_path.write_text(json.dumps(report))
            prompt.write_bytes(prompt.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'bytes mismatch'):
                load_candidate_prompt(model, prompt, report_path, config, weights)
