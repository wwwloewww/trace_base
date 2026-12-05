import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from trace_base.student_assets import sha256_file, verify_weights


class AssetVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shard = self.root / 'model.safetensors'
        save_file({'a': torch.ones(2)}, shard)
        index = self.root / 'model.safetensors.index.json'
        index.write_text(json.dumps({'weight_map': {'a': shard.name}}))
        expected = {'model_id': 'fixture', 'revision': 'fixture-revision',
                    'files': {shard.name: {'size': shard.stat().st_size, 'sha256': sha256_file(shard)}}}
        self.expected = self.root / 'expected.json'
        self.expected.write_text(json.dumps(expected))
        self.verified = self.root / 'verified.json'
        self.record = {**expected, 'index_sha256': sha256_file(index), 'tensor_count': 1,
                      'status': 'all_local_shards_verified_against_official_sha256'}
        self.verified.write_text(json.dumps(self.record))

    def test_verified_assets_and_tampered_same_size_weight(self):
        self.assertEqual(verify_weights(self.root, self.expected, self.verified), self.record)
        path = self.root / 'model.safetensors'
        value = bytearray(path.read_bytes())
        value[-1] ^= 1
        path.write_bytes(value)
        with self.assertRaisesRegex(ValueError, 'integrity'):
            verify_weights(self.root, self.expected, self.verified)

    def test_metadata_only_and_index_substitution_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'not completed'):
            verify_weights(self.root, self.expected, self.expected)
        path = self.root / 'model.safetensors.index.json'
        path.write_text(json.dumps({'weight_map': {'different_tensor': 'model.safetensors'}}))
        self.record['index_sha256'] = sha256_file(path)
        self.verified.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError, 'tensor headers'):
            verify_weights(self.root, self.expected, self.verified)
