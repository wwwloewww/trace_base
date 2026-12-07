"""Expansion preserves reserved R2 and never admits small pools prematurely."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_extension import plan_cohorts,selection_count

class ExtensionTests(unittest.TestCase):
    def test_complete_four_family_train_partition_preserves_existing_R2(self):
        original=[f'train-{i}' for i in range(512)];r2=[f'train-{i}' for i in range(512,768)]
        protocol={'train_r1_order':original,'train_r2_order':r2,'eval':{'valid_seen':{'task_ids':['seen']},'valid_unseen':{'task_ids':['unseen']}}}
        games=[SimpleNamespace(task_id=f'train-{i}',family=('Clean','Heat','Cool','PickTwo')[i%4]) for i in range(1000)]
        games += [SimpleNamespace(task_id='seen',family='Clean'),SimpleNamespace(task_id='unseen',family='Heat'),SimpleNamespace(task_id='excluded',family='Other')]
        a=plan_cohorts(protocol,games);b=plan_cohorts(protocol,list(reversed(games)))
        self.assertEqual(a,b);self.assertEqual(a['train_r2_reserved_task_ids'],r2)
        self.assertEqual(a['train_r1_order'][:512],original);self.assertEqual(len(a['extra_train_order']),232)
        self.assertEqual(set(a['train_r1_order'])|set(r2),{f'train-{i}' for i in range(1000)})
        self.assertFalse(set(a['train_r1_order'])&set(r2))

    def test_100_to_159_requires_both_explicit_authorization_and_full_exhaustion(self):
        for count in (99,100,101,159):
            self.assertEqual(selection_count(count,exhausted=False,authorized=True),(None,False))
            self.assertEqual(selection_count(count,exhausted=True,authorized=False),(None,False))
        self.assertEqual(selection_count(99,exhausted=True,authorized=True),(None,False))
        self.assertEqual(selection_count(101,exhausted=True,authorized=True),(101,True))
        self.assertEqual(selection_count(159,exhausted=True,authorized=True),(159,True))
        self.assertEqual(selection_count(160),(160,False))

if __name__=='__main__':unittest.main()
