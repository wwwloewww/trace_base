"""Only a globally complete scan may authorize the next reflection seed."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import run_modern_bfcl_step1 as pipeline


class Step1SchedulingTests(unittest.TestCase):
    def test_known_archive_failure_recovers_same_prefill_and_preserves_failed_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'old';(folder/'retrieved').mkdir(parents=True)
            plan=folder/'plan.json';plan.write_text(json.dumps({'id':'cross-modern-bfcl-r1-root-prefill-s1-v2','slot':1}))
            (folder/'retrieved/worker.log').write_text('in archive_chunk\n assert h.hexdigest()==digest\nAssertionError\n')
            pointer=root/'bfcl-r1-root-prefill-s1-job.json';pointer.write_text(json.dumps({'plan':str(plan)}))
            with patch.object(pipeline,'capability',return_value={}),patch.object(pipeline,'dispatch',return_value=Path('retry-plan')) as submit:
                self.assertTrue(pipeline.recover_transfer(pointer,plan,{'error_type':None}))
            state=json.loads(pointer.read_text());self.assertEqual(state['previous_plan'],str(plan));self.assertEqual(state['infra_retries'],1)
            self.assertEqual(submit.call_args.args[0],1);self.assertIn('--min-index',submit.call_args.args[3])
            self.assertFalse(submit.call_args.kwargs['spec']['model_or_split_or_seed_changes'])

    def test_model_failure_and_exhausted_retries_are_not_resampled(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'retrieved').mkdir();plan=root/'plan.json';plan.write_text('{}')
            pointer=root/'bfcl-r1-root-prefill-s1-job.json';pointer.write_text(json.dumps({'plan':str(plan)}))
            (root/'retrieved/worker.log').write_text('CUDA out of memory\n')
            with patch.object(pipeline,'dispatch') as submit:
                self.assertFalse(pipeline.recover_transfer(pointer,plan,{'error_type':None}))
                pointer.write_text(json.dumps({'plan':str(plan),'infra_retries':2}))
                self.assertFalse(pipeline.recover_transfer(pointer,plan,{'error_type':'TimeoutError'}))
                submit.assert_not_called()

    def pointers(self,directory):
        root=Path(directory)
        for shard in range(3):(root/f'bfcl-r1-shard{shard}-job.json').write_text('{}')
        return root

    def test_partial_scan_never_submits_an_additional_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.pointers(directory)
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'baseline',return_value={'status':'running'}), \
                 patch.object(pipeline,'received',side_effect=[Path('one'),None,None]), \
                 patch.object(pipeline,'payload',return_value={'tasks':134}),patch.object(pipeline,'dispatch') as submit:
                state=pipeline.advance();self.assertEqual(state['collection']['complete_shards'],1)
                submit.assert_not_called()

    def test_complete_initial_scan_submits_only_one_audit_before_more_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.pointers(directory)
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'baseline',return_value={'status':'complete'}), \
                 patch.object(pipeline,'received',return_value=Path('done')),patch.object(pipeline,'payload',return_value={'tasks':133}), \
                 patch.object(pipeline,'capability',return_value={}),patch.object(pipeline,'dispatch',return_value=Path('audit')) as submit:
                pipeline.advance();self.assertEqual(submit.call_count,1)
                self.assertEqual(submit.call_args.args[2],'modern_finalize_bfcl_pool.py')
                self.assertTrue((root/'bfcl-r1-pass0-audit-job.json').exists())

    def test_authorized_extra_pass_uses_all_five_retained_slots_and_ignores_prior_successes_in_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.pointers(directory);(root/'bfcl-r1-pass0-audit-job.json').write_text('{}')
            audit={'status':'additional_seed_pass_required','next_pass_proof':'frozen-global-proof.json'}
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'ROOT',root), \
                 patch.object(pipeline,'baseline',return_value={'status':'complete'}), \
                 patch.object(pipeline,'received',return_value=Path('done')), \
                 patch.object(pipeline,'payload',side_effect=[{'tasks':134},{'tasks':133},{'tasks':133},audit]), \
                 patch.object(pipeline,'capability',return_value={}),patch.object(pipeline,'dispatch',return_value=Path('new-plan')) as submit:
                (root/'evidence/bfcl_v4_mt').mkdir(parents=True)
                pipeline.advance();self.assertEqual([call.args[0] for call in submit.call_args_list],[1,2,3,4,5])
                for call in submit.call_args_list:
                    args=call.args[3];self.assertEqual(args[args.index('--reflection-pass')+1],'1')
                    self.assertEqual(args[args.index('--seed-pass-proof')+1],'frozen-global-proof.json')
                    self.assertEqual(args[args.index('--shards')+1],'5')

    def test_existing_extra_pass_is_monitored_instead_of_restarting_the_prior_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.pointers(directory);(root/'bfcl-r1-pass0-audit-job.json').write_text('{}')
            for shard in range(5):(root/f'bfcl-r1-pass1-shard{shard}-job.json').write_text('{}')
            (root/'evidence/bfcl_v4_mt').mkdir(parents=True)
            audit={'status':'additional_seed_pass_required','next_pass_proof':'proof.json'}
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'ROOT',root), \
                 patch.object(pipeline,'baseline',return_value={'status':'complete'}), \
                 patch.object(pipeline,'received',side_effect=[Path('done')]*4+[None]*5), \
                 patch.object(pipeline,'payload',side_effect=[{'tasks':134},{'tasks':133},{'tasks':133},audit]), \
                 patch.object(pipeline,'dispatch') as submit:
                state=pipeline.advance()
                self.assertEqual(state['collection'],{'reflection_pass':1,'complete_shards':0,'shards':5,'completed_tasks_in_finished_shards':0})
                submit.assert_not_called()

    def test_completed_extra_pass_gets_its_own_admission_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.pointers(directory);(root/'bfcl-r1-pass0-audit-job.json').write_text('{}')
            for shard in range(5):(root/f'bfcl-r1-pass1-shard{shard}-job.json').write_text('{}')
            (root/'evidence/bfcl_v4_mt').mkdir(parents=True)
            audit={'status':'additional_seed_pass_required','next_pass_proof':'proof.json'}
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'ROOT',root), \
                 patch.object(pipeline,'baseline',return_value={'status':'complete'}), \
                 patch.object(pipeline,'received',return_value=Path('done')), \
                 patch.object(pipeline,'payload',side_effect=[{'tasks':134},{'tasks':133},{'tasks':133},audit]+[{'tasks':66}]*5), \
                 patch.object(pipeline,'capability',return_value={}),patch.object(pipeline,'dispatch',return_value=Path('audit1')) as submit:
                state=pipeline.advance();self.assertTrue(state['pool_audit_pending'])
                self.assertEqual(submit.call_count,1)
                args=submit.call_args.args[3];self.assertEqual(args[args.index('--through-pass')+1],'1')
                self.assertTrue((root/'bfcl-r1-pass1-audit-job.json').exists())
