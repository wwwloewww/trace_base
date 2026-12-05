import copy
import json
import tempfile
import unittest
from pathlib import Path

from trace_base.analyst import discover, discover_batched, label_candidate, materialize_capability, selection_candidates
from trace_base.cli import load_config
from trace_base.storage import Store, digest


class Analyst:
    mock = True
    model = 'mock-d'

    def __init__(self):
        self.messages = []
        self.settings = []
        self.invalid = False

    def complete(self, key, messages, **kwargs):
        self.messages.append(messages)
        self.settings.append(kwargs)
        payload = json.loads(messages[1]['content'])
        value = {'label': 'LACKING' if payload['trajectory_id'] == 'failed' else 'PRESENT',
                 'rationale': 'synthetic evidence', 'evidence_message_indices': [99 if self.invalid else 0]}
        return {'choices': [{'message': {'content': json.dumps(value)}}]}


class AnalystTests(unittest.TestCase):
    def test_shared_branch_selection_checks_its_own_inputs(self):
        self.store.save_stage('labeling:source', {
            'config_hash': digest(self.config), 'trajectory_hash': digest(self.records),
            'candidates': [self.candidate]})
        schedule = {'config_hash': 'different-source-model'}
        self.assertEqual(selection_candidates(self.store,self.config,schedule,self.records,'branch'),
                         [self.candidate])
        with self.assertRaisesRegex(ValueError, 'source identity'):
            selection_candidates(self.store,self.config,schedule,self.records[:-1],'branch')
        changed = copy.deepcopy(self.config)
        changed['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'source identity'):
            selection_candidates(self.store,changed,schedule,self.records,'branch')

    def test_native_selection_requires_original_config_and_discovery(self):
        with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
            selection_candidates(self.store,self.config,{'config_hash':'other'},self.records,'d')
        schedule = {'config_hash':digest(self.config)}
        with self.assertRaisesRegex(ValueError, 'still incomplete'):
            selection_candidates(self.store,self.config,schedule,self.records,'d')
        self.store.save_stage('discovery:d:result', {'candidates':[self.candidate]})
        self.assertEqual(selection_candidates(self.store,self.config,schedule,self.records,'d'),
                         [self.candidate])

    def test_disjoint_rounds_aggregate_without_relabeling(self):
        api = Analyst()
        for run in range(self.config['diagnosis']['labeling_runs']):
            result = label_candidate(api,self.store,self.config,self.manifest,
                self.candidate,self.records,'parallel',run_index=run)
            self.assertEqual(result['run'], run)
            self.assertIsNone(self.store.stage('labels:parallel:'+self.candidate['capability_id']+':aggregate'))
        calls = len(api.messages)
        result = label_candidate(api,self.store,self.config,self.manifest,
            self.candidate,self.records,'parallel')
        self.assertEqual(len(api.messages),calls)
        self.assertTrue(result['selected'])

    def test_uncapped_discovery_does_not_cap_merge_input(self):
        records = copy.deepcopy(self.records)
        for record in records:
            record['messages'][0]['content'] = 'x' * 65000
        candidate = {**self.candidate, 'definition': 'evidence ' * 8000}
        class Uncapped:
            mock = True
            model = 'kimi-k3.1-pro'
            default_input_token_limit = None
            def complete(inner, key, messages, **kwargs):
                self.assertIsNone(kwargs['max_tokens'])
                payload = json.loads(messages[1]['content'])
                if 'trajectories' in payload:
                    value = {**candidate, 'evidence_trajectory_ids':
                             [r['trajectory_id'] for r in payload['trajectories']]}
                else:
                    self.assertGreater(len(messages[1]['content']), 64000)
                    value = payload['proposals'][0]
                return {'choices': [{'message': {'content': json.dumps({'candidates': [value]})}}]}
        result = discover_batched(Uncapped(), self.store, self.config, self.manifest,
                                  records, 'uncapped')
        self.assertEqual(result['batches'], 2)
        self.assertEqual(result['status'], 'candidates')

    def test_batched_discovery_reads_complete_records_and_replays_without_calls(self):
        records = copy.deepcopy(self.records)
        for r in records:
            r['messages'][0]['content'] = 'evidence ' * 600
        class Batched:
            mock = True
            model = 'fixture'
            default_input_token_limit = 12000
            calls = []
            def complete(inner, key, messages, **kwargs):
                payload = json.loads(messages[1]['content'])
                inner.calls.append(payload)
                if 'trajectories' in payload:
                    ids = [r['trajectory_id'] for r in payload['trajectories']]
                    value = [{**self.candidate, 'evidence_trajectory_ids':ids}]
                else:
                    value = [payload['proposals'][0]]
                return {'choices':[{'message':{'content':json.dumps({'candidates':value})}}]}
        provider = Batched()
        prepared = []
        result = discover_batched(provider,self.store,self.config,self.manifest,records,'batch',
                                  batch_runner=lambda batches: prepared.extend(batches))
        self.assertEqual([[r['trajectory_id'] for r in batch] for batch in prepared],
                         [['failed'], ['passed']])
        seen = [r for p in provider.calls if 'trajectories' in p for r in p['trajectories']]
        self.assertEqual([r['trajectory_id'] for r in seen], ['failed','passed'])
        self.assertEqual([r['messages'] for r in seen],[r['messages'] for r in records])
        self.assertEqual(result['batches'],2)
        count=len(provider.calls)
        self.assertEqual(result,discover_batched(provider,self.store,self.config,self.manifest,records,'batch'))
        self.assertEqual(len(provider.calls),count)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = load_config('configs/pilot.toml')
        self.store = Store(Path(self.tmp.name) / 'ledger.sqlite', self.config, True)
        self.addCleanup(self.store.db.close)
        self.manifest = {'manifest_hash': 'fixture', 'splits': {'train_diagnose': ['1', '2']}}
        self.candidate = {'capability_id': 'c', 'name': 'Check', 'definition': 'Check first',
                          'evidence_trajectory_ids': ['failed']}
        base = dict(mock=True, split='train_diagnose', environment_version='fixture', seed=17,
            producer_role='student', producer_model='tiny', package_id=None, package_version=None,
            messages=[{'role': 'assistant', 'content': 'synthetic evidence'}], tool_calls=[], tool_results=[],
            terminal_status='completed', behavior_check_results={}, validation_errors=[], api_usage={},
            estimated_cost=0., latency=0.)
        self.records = [{**base, 'task_id': '1', 'trajectory_id': 'failed', 'success': False, 'benchmark_score': 0.},
                        {**base, 'task_id': '2', 'trajectory_id': 'passed', 'success': True, 'benchmark_score': 1.}]

    def test_ten_separate_rounds_and_cached_replay(self):
        provider = Analyst()
        result = label_candidate(provider, self.store, self.config, self.manifest, self.candidate, self.records, 'd1')
        self.assertTrue(result['selected'])
        self.assertEqual(result['consistency_count'], 10)
        self.assertEqual(len(provider.messages), 20)
        self.assertTrue(all(s['temperature'] == 0.2 for s in provider.settings))
        for messages in provider.messages:
            self.assertEqual(len(messages), 2)
            payload = json.loads(messages[1]['content'])
            self.assertNotIn('success', payload)
            self.assertNotIn('judgments', payload)
            self.assertNotIn('labels', payload)
        self.assertEqual(result, label_candidate(provider, self.store, self.config, self.manifest,
                                                self.candidate, self.records, 'd1'))
        self.assertEqual(len(provider.messages), 20)

    def test_promoted_capability_requires_original_evidence_and_one_selection(self):
        provider = Analyst()
        label_candidate(provider, self.store, self.config, self.manifest, self.candidate, self.records, 'd1')
        capability = materialize_capability(self.store, self.config, self.manifest, self.records,
                                            'd1', 'c', mock=True, select=True)
        self.assertEqual(capability['selection_status'], 'selected')
        self.assertEqual(capability['consistency_count'], 10)
        self.assertEqual(capability['evidence_task_ids'], ['1'])
        self.assertEqual(len(capability['label_run_ids']), 10)
        changed = copy.deepcopy(self.records)
        changed[0]['messages'][0]['content'] = 'changed evidence'
        with self.assertRaisesRegex(ValueError, 'source identity'):
            materialize_capability(self.store, self.config, self.manifest, changed, 'd1', 'c', mock=True)
        second = {**self.candidate, 'capability_id': 'second'}
        label_candidate(provider, self.store, self.config, self.manifest, second, self.records, 'd1')
        with self.assertRaisesRegex(ValueError, 'immutable'):
            materialize_capability(self.store, self.config, self.manifest, self.records,
                                  'd1', 'second', mock=True, select=True)

    def test_invalid_evidence_fails_without_imputing_na(self):
        provider = Analyst()
        provider.invalid = True
        with self.assertRaisesRegex(ValueError, 'evidence indices'):
            label_candidate(provider, self.store, self.config, self.manifest, self.candidate, self.records, 'd1')
        self.assertIsNone(self.store.stage('labels:d1:c:aggregate'))

    def test_indexed_labels_preserve_bad_response_and_resolve_provenance(self):
        provider = Analyst()
        provider.mock = False
        provider.model = self.config['api']['analyst']
        records = [{**r, 'mock': False} for r in self.records]
        bad_key = 'labels:indexed:c:run0:failed:output'
        bad = {'label': 'LACKING', 'rationale': 'wrong index', 'evidence_message_indices': [99]}
        self.store.save_stage(bad_key, bad)
        result = label_candidate(provider, self.store, self.config, self.manifest,
                                 self.candidate, records, 'indexed')
        self.assertTrue(result['selected'])
        self.assertEqual(self.store.stage(bad_key), bad)
        payload = json.loads(provider.messages[0][1]['content'])
        self.assertEqual(payload['allowed_evidence_message_indices'], [0])
        self.assertEqual(payload['messages'][0]['message_index'], 0)
        cap = materialize_capability(self.store, self.config, self.manifest, records,
                                     'indexed', 'c', mock=False, select=True)
        self.assertEqual(cap['selection_status'], 'selected')
        from unittest.mock import patch
        with patch('trace_base.analyst.request_label', side_effect=AssertionError('must reuse resolution')):
            replay = label_candidate(provider, self.store, self.config, self.manifest,
                                     self.candidate, records, 'indexed')
        self.assertEqual(replay, result)


    def test_different_module_states_cannot_share_diagnosis(self):
        provider = Analyst()
        records = copy.deepcopy(self.records)
        records[0]['producer_identity'] = {'module_ids': ['p1']}
        with self.assertRaisesRegex(ValueError, 'mix student'):
            discover(provider, self.store, self.config, self.manifest, records, 'mixed')
        self.assertEqual(provider.messages, [])

    def test_all_success_and_test_data_never_trigger_discovery(self):
        provider = Analyst()
        records = copy.deepcopy(self.records)
        records[0].update(success=True, benchmark_score=1.)
        self.assertEqual(discover(provider, self.store, self.config, self.manifest, records, 'd1')['status'],
                         'insufficient_evidence')
        records[0]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'outside training'):
            discover(provider, self.store, self.config, self.manifest, records, 'd2')
        self.assertEqual(provider.messages, [])
