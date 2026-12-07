"""Guard the CUDA migration's fixed global batch and same-hardware inference statistics."""
import importlib.util,json,sys,unittest
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from cuda_train_generic_lora import logical_ranks,average_logical_gradients
from summarize_cuda_closure import paired_same_hardware,parity
from cuda_parallel_client import shard_items
from cuda_retain_allocation import matches_holder

class CudaClosureTests(unittest.TestCase):
    def test_retention_matches_only_original_holder_and_exact_project_slot(self):
        run='trace-h20-hold-20261207-slot01'
        self.assertTrue(matches_holder(['python3','scripts/aispace_hold.py','--run-id',run],run))
        self.assertFalse(matches_holder(['python3','runtime/cuda-service.py','--run-id',run],run))
        self.assertFalse(matches_holder(['python3','scripts/aispace_hold.py','--run-id','another-project'],run))
        self.assertFalse(matches_holder(['python3','scripts/aispace_hold.py','--run-id'],run))
    def test_replica_layout_runs_each_of_92_frozen_items_once(self):
        items=list(range(92))
        for n in (1,2,3):
            shards=shard_items(items,n)
            self.assertEqual(sorted(i for shard in shards for i in shard),items)
            self.assertLessEqual(max(map(len,shards))-min(map(len,shards)),1)
    def test_single_card_accumulation_is_original_eight_sample_update(self):
        torch.manual_seed(17)
        original=torch.nn.Linear(3,2).double();accumulated=torch.nn.Linear(3,2).double()
        accumulated.load_state_dict(original.state_dict());x=torch.randn(8,3,dtype=torch.float64);y=torch.randn(8,2,dtype=torch.float64)
        ((original(x)-y)**2).mean().backward()
        for i in logical_ranks(0,1):((accumulated(x[i])-y[i])**2).mean().backward()
        average_logical_gradients(list(accumulated.parameters()),1)
        for a,b in zip(original.parameters(),accumulated.parameters()):torch.testing.assert_close(a.grad,b.grad,rtol=1e-12,atol=1e-12)
        for world in (1,2,4):
            self.assertEqual(sorted(n for rank in range(world) for n in logical_ranks(rank,world)),list(range(8)))
            self.assertEqual(sum(n<4 for rank in range(world) for n in logical_ranks(rank,world)),4)

    def test_cross_hardware_scores_cannot_enter_paired_effect(self):
        with self.assertRaisesRegex(ValueError,'same GPU'):
            paired_same_hardware({}, {}, [],'MI308X','H20-141GB')

    def test_cross_hardware_parity_separates_behavior_and_success(self):
        old={'a':{'success':True,'turns':[{'state':1,'action':'take x','text':'take x'}]}}
        new={'a':{'success':True,'turns':[{'state':1,'action':'open x','text':'open x'}]}}
        result=parity(new,old,['a'])
        self.assertEqual(result['success_flip_task_ids'],[])
        self.assertEqual(result['first_action_changed_task_ids'],['a'])

    def test_frozen_schedule_uses_only_whole_completed_mi_cohorts(self):
        file=ROOT/'runs/alfworld/closure_cuda/protocol.json'
        if not file.exists():self.skipTest('Private runtime protocol absent')
        protocol=json.loads(file.read_text());cohorts=protocol['cohorts']
        self.assertEqual(len(cohorts),36);self.assertEqual(len({c['id'] for c in cohorts}),36)
        self.assertEqual(sum(c['reuse_complete_mi308x'] for c in cohorts),9)
        self.assertEqual(sum(c['mi308x_partial_episodes_excluded'] for c in cohorts),180)
        for c in cohorts:
            self.assertEqual(len(c['task_ids']),92);self.assertEqual(len(set(c['task_ids'])),92)
            self.assertEqual(c['hardware'],'MI308X' if c['reuse_complete_mi308x'] else 'H20-141GB')

if __name__=='__main__':unittest.main()
