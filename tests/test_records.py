import unittest
from pydantic import ValidationError
from trace_base.records import KnowledgePackage, Trajectory


class RecordTests(unittest.TestCase):
    def package(self):
        return dict(mock=True, package_id='p', version=1, parent_version=None, capability_id='c',
                    capability_definition='Check state before editing', applicability=['state-dependent action'],
                    non_applicability=[], expert_principles=['read first'], decision_rules=['check state'],
                    execution_procedure=['read state'], pitfalls_and_recovery=['refresh stale state'],
                    observable_behavior_checks=['read precedes write'], matched_task_ids=['1'],
                    task_match_rationales={'1': 'requires status check'}, revision_hypothesis='', change_summary='initial')

    def test_unknown_fields_and_missing_rationales_rejected(self):
        value = self.package()
        KnowledgePackage.model_validate(value)
        with self.assertRaises(ValidationError):
            KnowledgePackage.model_validate({**value, 'answer': 'hidden'})
        with self.assertRaises(ValidationError):
            KnowledgePackage.model_validate({**value, 'task_match_rationales': {}})

    def test_version_chain_is_strict(self):
        with self.assertRaises(ValidationError):
            KnowledgePackage.model_validate({**self.package(), 'version': 2, 'parent_version': 2})

    def test_infrastructure_failure_cannot_be_reported_as_zero_score(self):
        value = dict(mock=True, trajectory_id='t', task_id='1', split='train_demo', environment_version='fixture',
                     seed=17, producer_role='executor_b', producer_model='b', package_id=None, package_version=None,
                     messages=[], tool_calls=[], tool_results=[], terminal_status='environment_error',
                     benchmark_score=0.0, success=False, behavior_check_results={}, validation_errors=['failed'],
                     api_usage={}, estimated_cost=0.0, latency=0.0)
        with self.assertRaises(ValidationError):
            Trajectory.model_validate(value)
        Trajectory.model_validate({**value, 'benchmark_score': None, 'success': None})
