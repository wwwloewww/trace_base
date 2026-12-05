import importlib.util
from pathlib import Path
import tempfile
import unittest


class QueueTests(unittest.TestCase):
    def test_restarted_queue_does_not_submit_recovery_as_new_episode(self):
        spec=importlib.util.spec_from_file_location('queue_fixture','scripts/run_diagnosis_queue.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        schedule=[{'episode_id':'retry'}, {'episode_id':'fresh'}]
        pending=[{'episode_id':'retry', 'avoid_group':'llm_default'}]
        with tempfile.TemporaryDirectory() as directory:
            # A replacement slot has no old episode assignment after restart.
            row=module.next_episode(schedule,set(),Path(directory),pending)
            self.assertEqual(row['episode_id'],'fresh')
            self.assertEqual(pending[0]['episode_id'],'retry')
            self.assertIsNone(module.next_episode(schedule,{'fresh'},Path(directory),pending))

    def test_never_reselects_assigned_or_reported_episode(self):
        spec=importlib.util.spec_from_file_location('queue_fixture','scripts/run_diagnosis_queue.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        schedule=[{'episode_id':name} for name in ('done','running','next','last')]
        with tempfile.TemporaryDirectory() as directory:
            reports=Path(directory)
            (reports/'done.json').write_text('{}')
            assigned={'running'}
            first=module.next_episode(schedule,assigned,reports)
            self.assertEqual(first['episode_id'],'next')
            assigned.add(first['episode_id'])
            second=module.next_episode(schedule,assigned,reports)
            self.assertEqual(second['episode_id'],'last')
            assigned.add(second['episode_id'])
            self.assertIsNone(module.next_episode(schedule,assigned,reports))

    def test_recovery_interval_returns_to_stable_after_scoring(self):
        spec=importlib.util.spec_from_file_location('queue_fixture','scripts/run_diagnosis_queue.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            schedule=[{'episode_id':'sample'}]
            state={'slots':[], 'events':[]}
            self.assertEqual(module.polling_delay(state,schedule,root,600),600)
            (root/'sample.json').write_text('{"trajectory":{"benchmark_score":null}}')
            self.assertEqual(module.polling_delay(state,schedule,root,600),60)
            (root/'sample.json').unlink()
            state['slots']=[{'run_id':'run-retry1','episode_id':'sample'}]
            self.assertEqual(module.polling_delay(state,schedule,root,600),60)
            (root/'sample.json').write_text('{"trajectory":{"benchmark_score":0}}')
            self.assertEqual(module.polling_delay(state,schedule,root,600),600)
            state['pending_recovery']=[{'episode_id':'other'}]
            self.assertEqual(module.polling_delay(state,schedule,root,600),60)
            self.assertEqual(module.polling_delay(state,schedule,root,30),30)
