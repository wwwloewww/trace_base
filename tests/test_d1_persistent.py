import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class PersistentD1Tests(unittest.TestCase):
    def load_module(self):
        spec = importlib.util.spec_from_file_location('persistent_fixture', 'scripts/run_d1_persistent.py')
        module = importlib.util.module_from_spec(spec)
        import sys
        sys.path.insert(0, str(Path('scripts').resolve()))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        return module

    def test_gate_is_impossible_only_after_four_flips(self):
        module = self.load_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rep in ('a', 'b'):
                (root/'s1'/rep).mkdir(parents=True)
                for i in range(3):
                    (root/'s1'/rep/f'diag-d1-{i}.json').write_text(json.dumps({'trajectory': {
                        'task_id': str(i), 'seed': 101, 'benchmark_score': int(rep == 'a')}}))
            self.assertEqual(module.failed_modes(root), {})
            for rep in ('a', 'b'):
                (root/'s1'/rep/'diag-d1-3.json').write_text(json.dumps({'trajectory': {
                    'task_id': '3', 'seed': 101, 'benchmark_score': int(rep == 'a')}}))
            self.assertEqual(module.failed_modes(root)['s1']['flips'], 4)
            # A rejected mode is skipped before touching API providers or GPU.
            self.assertEqual(module.run_rows([{'configuration':'S1', 'replicate':'A'}],
                None, None, {}, {}, {}, root), 0)

    def test_resume_reconciles_reply_without_replaying_generation(self):
        module = self.load_module()
        values = {'student_rpc:r:0': {'fingerprint':'f'}}
        response = {'protocol':2, 'run_id':'r', 'sequence':0, 'request_fingerprint':'f',
                    'student_identity': {'model_id':'frozen'}, 'response': {'model':'frozen'}}
        store = Mock()
        store.db.execute.return_value = [('student_rpc:r:0',)]
        store.stage.side_effect = values.get
        store.save_stage.side_effect = lambda key, value, predecessor: values.update({key:value})
        student = SimpleNamespace(run_id='r', identity={'model_id':'frozen'}, store=store,
            receive=Mock(return_value=response), publish=Mock(), sequence=0)
        module.resume_sequence(student)
        self.assertEqual(student.sequence, 1)
        student.publish.assert_not_called()
        self.assertEqual(values['student_rpc:r:0:response'], response)
        # A controller can reconcile twice without another receive or publish.
        student.receive.reset_mock()
        module.resume_sequence(student)
        student.receive.assert_not_called()
        values['student_rpc:r:0:response']['response']['control'] = 'stopped'
        with self.assertRaisesRegex(ValueError, 'already stopped'):
            module.resume_sequence(student)

    def test_same_actor_fresh_environments_separate_stores_and_no_episode_stop(self):
        module = self.load_module()
        student = SimpleNamespace(sequence=0, run_id='persistent', close=Mock())
        adapter = SimpleNamespace(initial_messages=[], reset=Mock())
        stores = {}
        for key in [('s0', 'a'), ('s1', 'b')]:
            store = stores[key] = Mock()
            store.stage.return_value = None
            store.db.execute.return_value = []
            store.usage.return_value = {}
        configs = {m:{'benchmark':{'revision':'fixed'}} for m in ('s0','s1')}
        rows = [{'configuration':'S0','replicate':'A','task_id':'0','seed':101,'episode_id':'one'},
                {'configuration':'S1','replicate':'B','task_id':'1','seed':102,'episode_id':'two'}]
        calls = []
        def episode(a, s, simulator, judge, store, eid, task, seed, **kw):
            self.assertIs(s, student)
            self.assertEqual(kw['max_agent_calls'], 40)
            # A second coordinator reaches the same episode while the first
            # holds its claim and before any report exists.
            row = next(r for r in rows if r['episode_id'] == eid)
            other = SimpleNamespace(run_id='second-worker')
            self.assertEqual(module.run_rows([row], other, adapter, stores, configs, {}, root), 0)
            calls.append((task, store, simulator))
            s.sequence += 30
            return {'evaluation': {'reward':1}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode,rep in stores:
                (root/mode/rep).mkdir(parents=True)
            with patch.object(module, 'run_student_episode', side_effect=episode), \
                 patch.object(module, 'student_trajectory', return_value={'benchmark_score':1, 'task_id':'fixture', 'seed':101}):
                count = module.run_rows(rows, student, adapter, stores, configs,
                    {('s0','a'):('thinking','judge'),('s1','b'):('no-thinking','judge')}, root)
            self.assertEqual(count, 2)
            self.assertEqual(student.sequence, 60)
            self.assertEqual([c.args for c in adapter.reset.call_args_list], [('0',101),('1',102)])
            self.assertIsNot(calls[0][1], calls[1][1])
            student.close.assert_not_called()
