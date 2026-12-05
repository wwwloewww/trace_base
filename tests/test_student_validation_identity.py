import importlib.util
import unittest


spec = importlib.util.spec_from_file_location('student_validation_entry', 'scripts/run_student_smoke.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class StudentValidationIdentityTests(unittest.TestCase):
    def test_bare_and_candidate_cannot_be_substituted(self):
        config = {'student': {'model_id': 'student', 'revision': 'frozen', 'max_context': 16384}}
        bare = {'model_id': 'student', 'revision': 'frozen', 'max_context': 16384,
                'use_prompt': False, 'module_ids': [], 'prompt_sha256': None, 'max_new_tokens': 1024}
        artifact = 'a' * 64
        candidate = {**bare, 'use_prompt': True, 'module_ids': [artifact], 'prompt_sha256': 'b' * 64}
        entry.validate_remote_identity(bare, config)
        entry.validate_remote_identity(candidate, config, artifact)
        for identity, requested in ((bare, artifact), (candidate, None), (candidate, 'c' * 64)):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                entry.validate_remote_identity(identity, config, requested)
        for change in ({'revision': 'other'}, {'max_context': 8192}, {'prompt_sha256': None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                entry.validate_remote_identity({**candidate, **change}, config, artifact)

    def test_d2_configuration_and_content_are_bound_to_remote_identity(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from trace_base.student_protocol import inference_identity, inference_options
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'package.md'
            path.write_text('Use observed identifiers only.')
            config = {'diagnostic': {'stage': 'D2'}, 'student': {
                'model_id': 'student', 'revision': 'frozen', 'enable_thinking': True,
                'max_new_tokens': 4096, 'sampling': {'temperature':0.6,'top_p':0.95,'top_k':20},
                'text_package_path': str(path),
                'text_package_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}
            identity = {'model_id': 'student', 'revision': 'frozen', 'max_context': 8192,
                'use_prompt': False, 'module_ids': [], 'prompt_sha256': None,
                **inference_identity(config)}
            entry.validate_remote_identity(identity, config)
            for change in ({'enable_thinking': False}, {'max_new_tokens': 1024},
                           {'text_package_sha256': 'wrong'}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    entry.validate_remote_identity({**identity, **change}, config)
            path.write_text('Different rules.')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                inference_options(config)
            config['diagnostic']['stage'] = 'D1'
            with self.assertRaisesRegex(ValueError, 'requires the D2'):
                inference_options(config)
