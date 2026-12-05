"""CLI orchestration fixtures: admission and GPU loading are explicitly stubbed."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from trace_base.cli import load_config
from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.storage import Store, digest


class TrainingEntryTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('training_entry_fixture', 'scripts/train_student_prompt.py')
        self.entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.entry)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = load_config('configs/pilot.toml')
        self.config['soft_prompt'].update(global_batch_size=2, max_steps=2, max_epochs=2,
                                          max_sequence_length=64)
        self.ledger = self.root / 'fixture.sqlite'
        store = Store(self.ledger, self.config, mock=False)
        store.save_stage('package:fixture', {'fixture_only': True})
        store.db.close()
        (self.root / 'episodes.json').write_text('["fixture-episode"]')
        self.dataset = {'status': 'ready', 'samples': [
            {'input_ids': [1, 4, 5], 'attention_mask': [1, 1, 1], 'labels': [-100, -100, 5]},
            {'input_ids': [1, 6, 7], 'attention_mask': [1, 1, 1], 'labels': [-100, -100, 7]}]}
        self.dataset['dataset_hash'] = digest(self.dataset)
        torch.manual_seed(3)
        backbone = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, max_position_embeddings=64))
        self.model = FrozenSoftPrompt(backbone, 3, seed=17)
        self.argv = ['train', '--ledger', str(self.ledger), '--package-stage', 'package:fixture',
            '--behavior-stage', 'behavior:fixture', '--episodes', str(self.root / 'episodes.json'),
            '--seed', '17', '--output', str(self.root / 'trained')]

    def run_entry(self, dataset):
        with patch('sys.argv', self.argv), patch.object(self.entry, 'load_config', return_value=self.config), \
             patch.object(self.entry, 'Retail'), patch.object(self.entry, 'load_student_tokenizer'), \
             patch.object(self.entry, 'build_demo_dataset', return_value=dataset), \
             patch.object(self.entry, 'load_student', return_value=(copy.deepcopy(self.model), None, {'fixture': True})) as loader:
            self.entry.main()
            return loader

    def test_completed_checkpoint_replay_preserves_artifact_and_ledger(self):
        self.run_entry(self.dataset)
        path = self.root / 'trained' / 'training-report.json'
        first = json.loads(path.read_text())
        self.assertFalse(first['module_registered'])
        self.assertEqual(first['training']['step'], 2)
        for _ in range(4):
            self.run_entry(self.dataset)
            self.assertEqual(json.loads(path.read_text()), first)
        prompt_path = self.root / 'trained' / 'prompt.safetensors'
        original = prompt_path.read_bytes()
        prompt_path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            self.run_entry(self.dataset)
        self.assertNotEqual(prompt_path.read_bytes(), original, 'corruption must not be silently overwritten')

    def test_insufficient_dataset_never_loads_model(self):
        dataset = {**self.dataset, 'status': 'insufficient_demonstrations'}
        with patch.object(self.entry, 'load_student') as loader:
            # Patch the other dependencies directly so this loader records calls.
            with patch('sys.argv', self.argv), patch.object(self.entry, 'load_config', return_value=self.config), \
                 patch.object(self.entry, 'Retail'), patch.object(self.entry, 'load_student_tokenizer'), \
                 patch.object(self.entry, 'build_demo_dataset', return_value=dataset):
                with self.assertRaisesRegex(ValueError, 'admission thresholds'):
                    self.entry.main()
            loader.assert_not_called()
