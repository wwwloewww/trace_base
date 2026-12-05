import json
import tempfile
import unittest
from pathlib import Path

from trace_base.cli import load_config
from trace_base.storage import Store
from trace_base.teaching import generate_package, branch_teacher_config


class Teacher:
    mock = True
    model = 'mock-a'

    def __init__(self, package):
        self.package, self.calls = package, 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        return {'choices': [{'message': {'content': json.dumps(self.package)}}]}


class TeachingTests(unittest.TestCase):
    def test_branch_teacher_policy_preserves_live_config(self):
        for filename, model, effort in [
            ('pilot_16k_kimi.toml', 'kimi-k3.1-pro', None),
            ('pilot_16k_qwen4_xhigh.toml', 'qwen4-max', 'xhigh'),
            ('pilot_16k_deepseek_max.toml', 'deepseek-v4.1-flash-1017', 'max'),
        ]:
            original = load_config('configs/' + filename)
            before = json.dumps(original, sort_keys=True)
            effective = branch_teacher_config(original)
            self.assertEqual(json.dumps(original, sort_keys=True), before)
            self.assertEqual(effective['api']['teacher_a'], model)
            self.assertEqual(effective['api']['teacher_reasoning_effort'], effort)
            self.assertTrue(effective['api']['teacher_enable_thinking'])
            self.assertTrue(effective['api']['teacher_unlimited_input'])
            self.assertIsNone(effective['api']['teacher_max_tokens'])
            self.assertEqual(effective['student'], original['student'])
            self.assertEqual(effective['teaching'], original['teaching'])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = load_config('configs/pilot.toml')
        self.store = Store(Path(self.tmp.name) / 'run.sqlite', self.config, True)
        self.addCleanup(self.store.db.close)
        self.manifest = {'manifest_hash': 'fixture', 'splits': {
            'train_diagnose': ['1', '2'], 'train_demo': ['1', '2'], 'validation': ['3'], 'test': ['4']}}
        self.cap = dict(mock=True, capability_id='c', name='Read before write', definition='Check state',
            discovery_version='fixture', diagnostic_student_id='s', diagnostic_module_ids=[],
            evidence_task_ids=['1'], evidence_trajectory_ids=['t'], label_run_ids=[],
            coverage=.5, contrastive_gap=.5, consistency_count=8,
            selection_status='selected', selection_reason='mock fixture')
        self.package = dict(mock=True, package_id='p', version=1, parent_version=None, capability_id='c',
            capability_definition='Check state', applicability=['state edits'], non_applicability=[],
            expert_principles=['read first'], decision_rules=['inspect status'], execution_procedure=['read then write'],
            pitfalls_and_recovery=['refresh'], observable_behavior_checks=['read before write'],
            matched_task_ids=['1'], task_match_rationales={'1': 'requires status'},
            revision_hypothesis='', change_summary='initial')
        self.cards = [{'task_id': '1', 'description': 'Synthetic fixture', 'tools': []}]

    def run_teacher(self, teacher, **kwargs):
        return generate_package(teacher, self.store, self.config, self.manifest, self.cap,
                                self.cards, package_id='p', **kwargs)

    def test_valid_package_reuses_completed_stage(self):
        teacher = Teacher(self.package)
        first = self.run_teacher(teacher)
        self.assertEqual(first, self.run_teacher(teacher))
        self.assertEqual(teacher.calls, 1)

    def test_test_feedback_rejected_before_any_call(self):
        teacher = Teacher(self.package)
        with self.assertRaisesRegex(ValueError, 'test feedback'):
            self.run_teacher(teacher, feedback=[{'split': 'test', 'task_id': '4', 'summary': 'secret'}])
        self.assertEqual(teacher.calls, 0)

    def test_invented_task_and_revision_task_drift_rejected(self):
        teacher = Teacher({**self.package, 'matched_task_ids': ['4'], 'task_match_rationales': {'4': 'invented'}})
        with self.assertRaisesRegex(ValueError, 'outside training'):
            self.run_teacher(teacher)
        teacher.package = self.package
        self.run_teacher(teacher)
        teacher.package = {**self.package, 'version': 2, 'parent_version': 1,
            'matched_task_ids': ['2'], 'task_match_rationales': {'2': 'different'},
            'revision_hypothesis': 'change ordering', 'change_summary': 'changed'}
        self.cards.append({'task_id': '2', 'description': 'second fixture', 'tools': []})
        with self.assertRaisesRegex(ValueError, 'frozen matched'):
            self.run_teacher(teacher, parent=self.package)

    def test_revision_repair_does_not_relax_frozen_checks(self):
        self.run_teacher(Teacher(self.package))
        good = {**self.package, 'version':2, 'parent_version':1,
                'revision_hypothesis':'repair grounding', 'change_summary':'require exact evidence'}
        bad = {**good, 'observable_behavior_checks':['always passes']}
        class RepairTeacher(Teacher):
            def complete(inner, key, messages, **kwargs):
                inner.package = bad if inner.calls == 0 else good
                if inner.calls:
                    self.assertIn('frozen-fields-repair', key)
                    self.assertIn('read before write', messages[-1]['content'])
                return super().complete(key, messages, **kwargs)
        teacher = RepairTeacher(bad)
        result = self.run_teacher(teacher, parent=self.package, repair_revision=True)
        self.assertEqual(teacher.calls, 2)
        self.assertEqual(result['observable_behavior_checks'],self.package['observable_behavior_checks'])
