"""Dynamic task placement must preserve identities and model-specific gates."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_cross_model_dynamic_collection import identity
import run_cross_model_pipeline as pipeline
import run_cross_model_dynamic_collection as dynamic
from build_cross_model_pools import PoolInsufficientError

class DynamicCollectionTests(unittest.TestCase):
    def test_other_model_history_never_claims_B_games(self):
        entries=[(None,{'id':'cross-a-collect-r1x-dyn-aaa-v1','spec':{'items':['shared-official-game']}}),
                 (None,{'id':'cross-b-collect-r1a-dyn-bbb-v1','spec':{'items':['B-assigned']}})]
        self.assertEqual(dynamic.assigned_B_tasks(entries),{'B-assigned'})

    def test_only_handed_over_queue_can_be_repartitioned(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for slot,items in [(3,['preserved3','pending3']),(4,['preserved4','still-running4'])]:
                file=root/f'jobs/slot{slot:02d}-cross-b-collect-r1a-s{slot}-v1-qfix-v1/plan.json';file.parent.mkdir(parents=True)
                file.write_text(json.dumps({'spec':{'items':items}}))
            with patch.object(dynamic,'RUN',root):
                self.assertEqual(dynamic.blocked_legacy_tasks([]),{'preserved3','pending3','preserved4','still-running4'})
                self.assertEqual(dynamic.blocked_legacy_tasks([3]),{'preserved4','still-running4'})
                self.assertEqual(dynamic.blocked_legacy_tasks([4]),{'preserved3','pending3'})
                self.assertEqual(dynamic.blocked_legacy_tasks([3,4]),set())
    def test_game_ids_remain_unique_and_block_specific_independent_of_slot(self):
        tasks=[f'fixed-train-task-{i}' for i in range(512)]
        ids=[identity(task,'a' if i<256 else 'b') for i,task in enumerate(tasks)]
        self.assertEqual(len(set(ids)),512);self.assertTrue(all(len(i)<=100 for i in ids))
        self.assertTrue(all('fixed-train-task' not in i for i in ids));self.assertNotEqual(identity(tasks[0],'a'),identity(tasks[0],'b'))

    def test_insufficient_one_model_preserves_the_other_models_work(self):
        with tempfile.TemporaryDirectory() as directory:
            def phase(model,protocol):
                if model=='A':raise PoolInsufficientError('26 below required160')
                return 'collect_r2',('fixed-job',['task'])
            with patch.object(pipeline,'RUN',Path(directory)),patch.object(pipeline,'phase',phase):
                self.assertEqual(pipeline.checked_phase('A',{})[0],'needs_protocol_decision')
                self.assertEqual(pipeline.checked_phase('B',{})[0],'collect_r2')
                note=json.loads((Path(directory)/'A-protocol-decision-required.json').read_text())
                self.assertFalse(note['scientific_thresholds_changed']);self.assertFalse(note['training_started']);self.assertTrue(note['other_model_continues'])

if __name__=='__main__':unittest.main()
