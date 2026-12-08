import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_r2_extension import plan_roles, extension


class R2RoleTests(unittest.TestCase):
    def fixture(self):
        return {'train_r2_order':[f'r2-{i}' for i in range(256)],
                'eval':{'seen':{'task_ids':['seen']},'unseen':{'task_ids':['unseen']}}}, {'train_r1_order':['used-b','unused-a','used-a','unused-b']}

    def test_reassignment_preserves_all_original_R2_and_removes_unused_from_R1(self):
        protocol,r1=self.fixture();value=plan_roles(protocol,r1,['used-a','used-b'])
        self.assertEqual(value['effective_train_r1_order'],['used-b','used-a'])
        self.assertEqual(value['extra_train_order'],['unused-a','unused-b'])
        self.assertEqual(value['train_r2_order'][:256],protocol['train_r2_order'])
        self.assertEqual(value['train_r2_order'][256:],['unused-a','unused-b'])
        self.assertFalse(set(value['effective_train_r1_order'])&set(value['train_r2_order']))
        self.assertEqual(value['training_minimum_unchanged'],60)
        self.assertIsNone(extension('B',protocol))

    def test_eval_or_original_R2_cannot_be_reassigned(self):
        protocol,r1=self.fixture()
        for forbidden in ('seen','unseen','r2-0'):
            with self.assertRaises(AssertionError):plan_roles(protocol,{'train_r1_order':r1['train_r1_order']+[forbidden]},['used-a'])

    def test_foreign_or_unobserved_R1_identity_cannot_be_frozen_as_used(self):
        protocol,r1=self.fixture()
        with self.assertRaises(AssertionError):plan_roles(protocol,r1,['foreign'])


if __name__=='__main__':unittest.main()
