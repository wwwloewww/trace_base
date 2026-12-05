import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from scripts.evaluate_teacher_behaviors import evaluate_row
from trace_base.behavior_judge import PROMPT, result_key
from trace_base.cli import load_config
from trace_base.providers import Unpriced
from trace_base.storage import Store


class BehaviorBatchTests(unittest.TestCase):
    def test_spawned_workers_reuse_cached_judgments_without_api_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = str(Path(tmp) / 'state.sqlite')
            config = load_config('configs/pilot_16k_qwen4_xhigh.toml')
            # An unreachable endpoint ensures this test cannot make paid calls.
            config['api']['base_url'] = 'https://127.0.0.1:1/v1'
            store = Store(ledger, config, False)
            spec = {'checks': {'confirm': [{'kind': 'transcript_criterion',
                'applicability': 'mutation requested', 'requirement': 'confirm before action'}]},
                'evaluator': {'kind': 'transcript_llm_v1', 'model': config['api']['judge'],
                    'prompt': PROMPT, 'temperature': 0.0, 'max_tokens': 4096}}
            store.save_stage('behavior:fixture', spec)
            jobs = []
            for i in range(4):
                row = {'episode_id': 'fixture-' + str(i), 'task_id': str(i), 'seed': 101}
                episode = {'task_id': str(i), 'identity': {'seed': 101}, 'split': 'train_demo',
                    'messages': [{'role': 'assistant', 'content': 'Please confirm.'}]}
                store.save_stage('episode:' + row['episode_id'] + ':started', {'fixture': True})
                store.save_stage('episode:' + row['episode_id'] + ':result', episode)
                store.save_stage(result_key(spec, episode), {'checks': [{'name': 'confirm',
                    'verdict': 'PASS', 'rationale': 'observed', 'evidence_message_indices': [0]}]})
                jobs.append((ledger, config, 'fixture-not-a-key', Unpriced('test'),
                             'behavior:fixture', row))
            missing = {**jobs[0][-1], 'episode_id': 'missing'}
            jobs.append((*jobs[0][:-1], missing))
            store.db.close()
            with ProcessPoolExecutor(max_workers=2, mp_context=get_context('spawn')) as pool:
                results = list(pool.map(evaluate_row, jobs))
            self.assertEqual([r['status'] for r in results], ['evaluated'] * 4 + ['waiting'])
            store = Store(ledger, config, False)
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM reservations').fetchone()[0], 0)
            store.db.close()
            wrong = {**jobs[0][-1], 'seed': 102}
            with self.assertRaisesRegex(ValueError, 'schedule mismatch'):
                evaluate_row((*jobs[0][:-1], wrong))
