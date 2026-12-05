import copy
import tempfile
import unittest
from pathlib import Path

from trace_base.cli import load_config
from trace_base.demo_data import build_demo_dataset, check_behaviors
from trace_base.retail import Retail
from trace_base.storage import Store, digest
from trace_base.tokenization import load_student_tokenizer, assistant_turn_samples
from trace_base.student_context import student_system_prompt


class DemoAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = load_config('configs/pilot.toml')
        self.config['teaching'].update(min_accepted_demos=1, min_unique_tasks=1)
        self.store = Store(Path(self.tmp.name) / 'run.sqlite', self.config, True)
        self.addCleanup(self.store.db.close)
        self.adapter = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json')
        self.task = self.adapter.manifest['splits']['train_demo'][0]
        self.adapter.reset(self.task, 101)
        self.tokenizer = load_student_tokenizer('work/student/Qwen3-8B', 'manifests/student_tokenizer.json')
        self.package = dict(mock=True, package_id='p', version=1, parent_version=None, capability_id='c',
            capability_definition='Read catalog', applicability=['catalog questions'], non_applicability=[],
            expert_principles=['read catalog'], decision_rules=['read first'], execution_procedure=['read'],
            pitfalls_and_recovery=['retry failed reads'], observable_behavior_checks=['read catalog'],
            matched_task_ids=[self.task], task_match_rationales={self.task: 'synthetic fixture only'},
            revision_hypothesis='', change_summary='initial fixture')
        self.spec = {'capability_id': 'c', 'checks': {'read catalog': [
            {'kind': 'tool_success', 'tool': 'list_all_product_types'}]}}
        self.store.save_stage('behavior:initial', self.spec)
        system = student_system_prompt(self.adapter.visible_context()['instructions'])
        self.episode = {'mock': True, 'task_id': self.task, 'split': 'train_demo',
            'identity': {'mock': True, 'seed': 101, 'manifest_hash': self.adapter.manifest['manifest_hash'],
                         'package_hash': digest(self.package)},
            'termination': 'user_stop', 'errors': [], 'evaluation': {'reward_info': {'reward': 1}},
            'student_system': system, 'messages': [
                {'role': 'assistant', 'content': 'Hi! How can I help you today?'},
                {'role': 'user', 'content': 'List products.'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function',
                    'function': {'name': 'list_all_product_types', 'arguments': '{}'}}]},
                self.adapter.step('c1', 'list_all_product_types', {}),
                {'role': 'assistant', 'content': 'Here are the products.'}]}

    def save(self, name, episode):
        self.store.save_stage('episode:' + name + ':started', episode['identity'])
        self.store.save_stage('episode:' + name + ':result', episode)

    def build(self, ids, key='behavior:initial', mock=True):
        return build_demo_dataset(self.adapter, self.tokenizer, self.package, self.store,
                                  key, ids, self.config, mock=mock)

    def test_acceptance_masks_expert_context_and_deduplicates(self):
        self.save('a', self.episode)
        duplicate = {**self.episode, 'extra_timing': 1}
        self.save('b', duplicate)
        result = self.build(['a', 'b'])
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(len(result['accepted']), 1)
        self.assertIn('duplicate_trajectory', result['rejected'][0]['reasons'])
        self.assertEqual(len(result['samples']), 2)
        self.assertGreater(result['supervised_tokens'], 0)
        self.assertNotIn('expert_principles', self.tokenizer.decode(result['samples'][0]['input_ids']))
        self.assertIn('Transport format: choose exactly one action',
                      self.tokenizer.decode(result['samples'][0]['input_ids']))
        with self.assertRaisesRegex(ValueError, 'mock status'):
            self.build(['a'], mock=False)

    def test_missing_transport_or_teacher_knowledge_in_system_is_rejected(self):
        from tau2.agent.llm_agent import SYSTEM_PROMPT, AGENT_INSTRUCTION
        bare = SYSTEM_PROMPT.format(agent_instruction=AGENT_INSTRUCTION,
                                   domain_policy=self.adapter.visible_context()['instructions'])
        for name, system in [('missing-transport', bare),
                             ('teacher-leak', self.episode['student_system'] + '<expert_knowledge>read</expert_knowledge>')]:
            episode = copy.deepcopy(self.episode)
            episode['student_system'] = system
            self.save(name, episode)
            result = self.build([name])
            self.assertEqual(result['rejected'][0]['reasons'], ['student_context_mismatch'])

    def test_split_failure_and_posthoc_checks_are_rejected(self):
        wrong = copy.deepcopy(self.episode)
        wrong['split'] = 'test'
        self.save('wrong', wrong)
        result = self.build(['wrong'])
        self.assertEqual(result['status'], 'insufficient_demonstrations')
        self.assertIn('outside_matched_training_pool', result['rejected'][0]['reasons'])
        self.store.save_stage('behavior:late', self.spec)
        with self.assertRaisesRegex(ValueError, 'not frozen before'):
            self.build(['wrong'], key='behavior:late')
        broken = copy.deepcopy(self.episode)
        broken['messages'][3]['benchmark_tool_error'] = True
        self.save('broken', broken)
        self.assertIn('target_behavior_missing', self.build(['broken'])['rejected'][0]['reasons'])

    def test_generic_control_accepts_only_unconditioned_episodes(self):
        generic = copy.deepcopy(self.episode)
        generic['identity']['package_hash'] = digest(None)
        self.save('generic', generic)
        self.save('conditioned', self.episode)
        result = build_demo_dataset(self.adapter, self.tokenizer, self.package, self.store,
            'behavior:initial', ['generic', 'conditioned'], self.config,
            mock=True, generic_control=True)
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(len(result['accepted']), 1)
        self.assertIn('source_identity_mismatch', result['rejected'][0]['reasons'])
        self.assertTrue(result['generic_control'])
        self.assertEqual(result['conditioning_package_hash'], digest(None))
        self.assertIn('source_identity_mismatch', self.build(['generic'])['rejected'][0]['reasons'])
        # E1 retains the same observable-behavior gate as the conditioned arm.
        failed = copy.deepcopy(generic)
        failed['messages'][3]['benchmark_tool_error'] = True
        self.save('generic_failed', failed)
        rejected = build_demo_dataset(self.adapter, self.tokenizer, self.package, self.store,
            'behavior:initial', ['generic_failed'], self.config, mock=True, generic_control=True)
        self.assertIn('target_behavior_missing', rejected['rejected'][0]['reasons'])

    def test_model_claim_is_not_tool_evidence(self):
        checks = check_behaviors([{'role': 'assistant', 'content': 'I checked the catalog.'}],
                                self.spec['checks']['read catalog'])
        self.assertFalse(checks[0]['passed'])

    def test_training_screening_cannot_replace_target_applicability(self):
        from trace_base.behavior_judge import PROMPT, result_key
        spec = {'capability_id': 'c', 'checks': {'read catalog': [
            {'kind': 'transcript_criterion', 'applicability': 'catalog requested', 'requirement': 'read catalog'}]},
            'training_screening_checks': {'grounding': [
                {'kind': 'transcript_criterion', 'applicability': 'options presented', 'requirement': 'ground options'}]},
            'training_screening_source': {'split': 'train_diagnose'},
            'evaluator': {'kind': 'transcript_llm_v1', 'model': self.config['api']['judge'],
                          'prompt': PROMPT, 'temperature': 0.0, 'max_tokens': 4096}}
        for index, (base, extra, expected) in enumerate([
                ('NA', 'PASS', 'no_applicable_target_behavior'),
                ('PASS', 'FAIL', 'target_behavior_missing'), ('PASS', 'NA', None)]):
            key = f'behavior:screening-{index}'
            self.store.save_stage(key, spec)
            episode = copy.deepcopy(self.episode)
            episode['identity']['seed'] += index
            self.save(str(index), episode)
            judgment = {'checks': [{'name': name, 'verdict': verdict, 'rationale': 'fixture',
                                   'evidence_message_indices': [3] if verdict != 'NA' else []}
                                  for name, verdict in [('read catalog', base), ('grounding', extra)]]}
            self.store.save_stage(result_key(spec, episode), judgment)
            result = self.build([str(index)], key=key)
            if expected:
                self.assertIn(expected, result['rejected'][0]['reasons'])
            else:
                self.assertEqual(result['status'], 'ready')

    def test_overlength_turn_ratio_stops_above_ten_percent_without_truncation(self):
        episode = copy.deepcopy(self.episode)
        for i in range(8):
            episode['messages'].extend([{'role': 'user', 'content': 'Continue.'},
                {'role': 'assistant', 'content': ('large target ' * 200) if i == 7 else 'Short reply.'}])
        full = assistant_turn_samples(self.tokenizer, episode['student_system'], episode['messages'],
                                      self.adapter.visible_context()['tools'], max_length=100000)
        self.assertEqual(len(full), 10)
        self.config['soft_prompt']['max_sequence_length'] = len(full[-2]['input_ids']) + 128
        self.save('ten', episode)
        admitted = self.build(['ten'])
        self.assertEqual(admitted['status'], 'ready')
        self.assertEqual(len(admitted['samples']), 9)
        self.assertEqual(admitted['length_admission']['overlength_ratio'], .1)
        self.assertEqual(admitted['samples'][-1]['input_ids'], full[-2]['input_ids'])
        # Remove one short exchange: one out of nine now exceeds ten percent.
        shorter = copy.deepcopy(episode)
        del shorter['messages'][-4:-2]
        self.save('nine', shorter)
        blocked = self.build(['nine'])
        self.assertEqual(blocked['status'], 'sequence_length_protocol_revision_required')
        self.assertTrue(blocked['length_admission']['protocol_revision_required'])
        self.assertEqual(blocked['length_admission']['overlength_turns'], 1)
