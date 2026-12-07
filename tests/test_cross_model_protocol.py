"""Matched logical exposure, global normalization, and data-role regression checks."""
import json,sys,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_train import logical_draws,average_logical_gradients
from build_cross_model_pools import select_anchor_pool,selected_branch_anchors

class CrossModelProtocolTests(unittest.TestCase):
    def test_four_groups_have_exactly_same_one_epoch_wake_rows_and_rank_seeds(self):
        for n in (160,184,200):
            traces=[]
            for group in ('unanchored-kv','m1','unanchored-lora','dormant-lora'):
                draws=list(logical_draws(1,group,n,0));self.assertEqual(len(draws),n//4)
                wake=[(step,rank,index,17+step*8+rank) for step,rows in draws for rank,label,index in rows if label=='wake_r1']
                self.assertEqual(sorted(r[2] for r in wake),list(range(n)));traces.append(wake)
                self.assertTrue(all(len(rows)==(4 if group.startswith('unanchored') else 8) for _,rows in draws))
            self.assertTrue(all(t==traces[0] for t in traces))

    def test_round2_preserves_two_new_two_replay_and_half_half_dorm(self):
        for n2 in (60,72,96):
            draws=list(logical_draws(2,'m2',184,n2));self.assertTrue(40<=len(draws)<=54)
            r2=[]
            for _,rows in draws:
                self.assertEqual([r[0] for r in rows],list(range(8)))
                self.assertEqual([r[1] for r in rows],['wake_r2']*2+['wake_r1']*2+['dorm_r1']*2+['dorm_r2']*2)
                r2.extend(r[2] for r in rows[:2])
            self.assertEqual(set(r2),set(range(n2)))

    def test_exhausted_small_pool_uses_every_row_once_with_matched_partial_batches(self):
        for n in (100,101,102,103,157,158,159):
            traces=[]
            for group in ('unanchored-kv','m1','unanchored-lora','dormant-lora'):
                draws=list(logical_draws(1,group,n,0));self.assertEqual(len(draws),(n+3)//4)
                wake=[(step,rank,index,17+step*8+rank) for step,rows in draws for rank,label,index in rows if label=='wake_r1']
                self.assertEqual(sorted(r[2] for r in wake),list(range(n)));traces.append(wake)
                if not group.startswith('unanchored'):
                    dorm=[index for _,rows in draws for _,label,index in rows if label=='dorm_r1']
                    self.assertEqual(sorted(dorm),list(range(n)))
                    for _,rows in draws:self.assertEqual(sum(label=='wake_r1' for _,label,_ in rows),sum(label=='dorm_r1' for _,label,_ in rows))
            self.assertTrue(all(t==traces[0] for t in traces))

    def test_accumulated_four_and_eight_rank_gradients_match_global_mean(self):
        for n in (1,2,3,4,6,8):
            torch.manual_seed(17);x=torch.randn(n,3,dtype=torch.float64);y=torch.randn(n,2,dtype=torch.float64)
            a=torch.nn.Linear(3,2).double();b=torch.nn.Linear(3,2).double();b.load_state_dict(a.state_dict())
            ((a(x)-y)**2).mean().backward()
            for row,target in zip(x,y):((b(row)-target)**2).mean().backward()
            average_logical_gradients(list(b.parameters()),n)
            for left,right in zip(a.parameters(),b.parameters()):torch.testing.assert_close(left.grad,right.grad,rtol=1e-12,atol=1e-12)

    def test_anchor_selection_is_deterministic_and_never_duplicates(self):
        rows={(str(i),str(i)):{'action':('put' if i%2 else 'take')+' object','id':i} for i in range(200)}
        a=select_anchor_pool(rows,160);self.assertEqual(a,select_anchor_pool(rows,160));self.assertEqual(len({r['id'] for r in a}),160)
        self.assertEqual(sum(r['action'].startswith('take') for r in a),80)

    def test_anchor_support_uses_only_selected_wake_branches_and_excludes_wake_state(self):
        wake=[{'task_id':'task','prompt_sha256':'trigger','source_branch':'selected'}]
        candidates={('task','trigger','selected'):{'task_id':'task','prompt_sha256':'trigger','source_branch':'selected'},
            ('task','next','other'):{'task_id':'task','prompt_sha256':'next','source_branch':'other'},
            ('task','next','selected'):{'task_id':'task','prompt_sha256':'next','source_branch':'selected'},
            ('task','unrelated','other'):{'task_id':'task','prompt_sha256':'unrelated','source_branch':'other'}}
        result=selected_branch_anchors(candidates,wake)
        self.assertEqual(set(result),{('task','next')});self.assertEqual(result[('task','next')]['source_branch'],'selected')

    def test_current_frozen_cohorts_are_disjoint_and_unseen_exact(self):
        p=ROOT/'runs/alfworld/cross_model/protocol.json'
        if not p.exists():self.skipTest('Private execution protocol absent')
        d=json.loads(p.read_text());r1=set(d['train_r1_order']);r2=set(d['train_r2_order'])
        self.assertEqual(len(r1),512);self.assertEqual(len(r2),256);self.assertFalse(r1&r2)
        for v in d['eval'].values():self.assertEqual(len(v['task_ids']),92);self.assertFalse((r1|r2)&set(v['task_ids']))
        self.assertEqual(d['eval']['valid_unseen']['sha256'],'77896e7c57386a18e65a6716824c9a5f738d01c4a87bac15ab5c87a35492675c')

if __name__=='__main__':unittest.main()
