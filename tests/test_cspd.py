import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.prefix_robust import build_prefix_plan
from trace_base.training import PromptTrainer
from trace_base.prompt_artifact import compose_candidate_prompts, load_candidate_prompt
from trace_base.student_assets import sha256_file
from trace_base.storage import digest
from trace_base.generation import greedy_decode


class CSPDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = FrozenSoftPrompt(Qwen3ForCausalLM(Qwen3Config(vocab_size=32,
            hidden_size=16, intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, max_position_embeddings=512)), 3,
            seed=17, bos_token_id=1, system_header_ids=[2, 3])
        self.samples = [{'input_ids': [1, 2, 3, 4+i, 30, 31], 'attention_mask': [1]*6,
                         'labels': [-100]*4+[30,31], 'task_id': str(i), 'trajectory_hash': str(i)}
                        for i in range(12)]
        self.config = {'global_batch_size': 2, 'micro_batch_size': 1, 'max_steps': 2, 'max_epochs': 1,
                       'max_sequence_length': 512, 'learning_rate': .003, 'weight_decay': 0.,
                       'warmup_ratio': .25, 'min_lr_ratio': .1, 'gradient_clip': 1.,
                       'prefix_robust': True, 'insertion_rule': 'after_system_header'}

    def test_prefix_plan_uses_only_other_training_inputs_and_is_deterministic(self):
        plan = build_prefix_plan(self.samples, header_length=2, bos_token_id=1)
        self.assertEqual(plan, build_prefix_plan(copy.deepcopy(self.samples), header_length=2, bos_token_id=1))
        self.assertTrue(any(p['token_ids'] for p in plan))
        self.assertTrue(any(not p['token_ids'] for p in plan))
        for i, p in enumerate(plan):
            if p['token_ids']:
                self.assertTrue(128 <= len(p['token_ids']) <= 256)
                self.assertTrue(set(p['token_ids']) <= set(range(4, 16)) - {4+i})
                self.assertNotIn(digest(self.samples[i]), p['donor_hashes'])

    def test_system_header_prefix_mask_gradient_and_inference_omission(self):
        ids = torch.tensor([self.samples[0]['input_ids']])
        labels = torch.tensor([self.samples[0]['labels']])
        prefix = torch.tensor([8, 9, 10])
        prepared = self.model.prepare(ids, torch.ones_like(ids), labels, prefix_token_ids=prefix)
        self.assertEqual(prepared['labels'].tolist(), [[-100]*10+[30,31]])
        embeds = self.model.backbone.get_input_embeddings()
        torch.testing.assert_close(prepared['inputs_embeds'][0, :3], embeds(ids)[0, :3])
        torch.testing.assert_close(prepared['inputs_embeds'][0, 3:6], embeds(prefix))
        torch.testing.assert_close(prepared['inputs_embeds'][0, 6:9], self.model.prompt)
        self.model(ids, torch.ones_like(ids), labels, prefix_token_ids=prefix).loss.backward()
        self.assertGreater(self.model.prompt.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.backbone.parameters()))
        self.assertEqual(self.model.prepare(ids, torch.ones_like(ids))['inputs_embeds'].shape[1], 9)
        with self.assertRaises(ValueError):
            self.model.prepare(ids, torch.ones_like(ids), prefix_token_ids=prefix)

    def test_augmented_training_resume_matches_and_checks_context(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b, c = [copy.deepcopy(self.model) for _ in range(3)]
            def trainer(model, name, config=None):
                return PromptTrainer(model, self.samples, config or self.config,
                                     Path(directory)/name, identity={'fixture': True}, seed=17)
            full = trainer(a, 'full').run()
            trainer(b, 'resume').run(stop_after=1)
            resumed = trainer(c, 'resume').run()
            self.assertEqual(full, resumed)
            torch.testing.assert_close(a.prompt, c.prompt, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, 'context'):
                trainer(copy.deepcopy(self.model), 'too-long', {**self.config, 'max_sequence_length': 10})

    def test_ordered_composition_roundtrip_and_cached_generation(self):
        config = {'soft_prompt': {'length': 3, 'embedding_dimension': 16}}
        weights = {'fixture': True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parts = []
            for seed in (17, 29):
                path = root/str(seed)
                path.mkdir()
                identity = {'kind': 'candidate_prompt_not_registered_module', 'config_hash': digest(config),
                            'weights_hash': digest(weights), 'dataset_hash': str(seed), 'package_hash': str(seed), 'seed': seed}
                artifact = digest({**identity, 'training_identity': str(seed)})
                with torch.no_grad():
                    self.model.prompt.add_(.1)
                self.model.save_prompt(path/'prompt.safetensors', artifact)
                report = {**identity, 'artifact_identity': artifact, 'training': {'identity': str(seed), 'complete': True},
                          'prompt_sha256': sha256_file(path/'prompt.safetensors')}
                (path/'training-report.json').write_text(json.dumps(report))
                parts.append(path)
            first = compose_candidate_prompts(parts, root/'ab', config, weights)
            reverse = compose_candidate_prompts(parts[::-1], root/'ba', config, weights)
            self.assertNotEqual(first['artifact_id'], reverse['artifact_id'])
            self.assertNotEqual(first['tensor_sha256'], reverse['tensor_sha256'])
            load_candidate_prompt(self.model, root/'ab/prompt.safetensors', root/'ab/training-report.json', config, weights)
            self.assertEqual(tuple(self.model.prompt.shape), (6,16))
            self.assertFalse(self.model.prompt.requires_grad)
            ids = torch.tensor([[1,2,3,4]])
            seen = []
            generated = greedy_decode(self.model, ids, eos_token_ids=[], max_new_tokens=2,
                observer=lambda step, logits, size: seen.append((logits, size)))
            self.assertEqual([s for _,s in seen], [10,11])
            for step, (cached, _) in enumerate(seen):
                current = torch.cat((ids, ids.new_tensor([generated['token_ids'][:step]])), dim=1)
                logits = self.model(current, torch.ones_like(current)).logits[:, -1]
                torch.testing.assert_close(cached, logits, atol=1e-6, rtol=1e-5)

    def test_variable_prefix_batch_matches_single_sample_gradients_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b, c = [copy.deepcopy(self.model) for _ in range(3)]
            def trainer(model, name, micro):
                return PromptTrainer(model, self.samples, {**self.config, 'micro_batch_size': micro},
                                     Path(directory)/name, identity={'fixture': True}, seed=17)
            one = trainer(a, 'one', 1).run()
            trainer(b, 'two', 2).run(stop_after=1)
            two = trainer(c, 'two', 2).run()
            self.assertEqual(one['prefix_robust'], two['prefix_robust'])
            for x,y in zip(one['history'],two['history']):
                self.assertEqual(x['sample_indices'],y['sample_indices'])
                self.assertEqual(x['supervised_tokens'],y['supervised_tokens'])
                self.assertAlmostEqual(x['loss'],y['loss'],places=5)
            torch.testing.assert_close(a.prompt,c.prompt,atol=2e-6,rtol=1e-4)
