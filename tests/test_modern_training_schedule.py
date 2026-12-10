"""Admission and single-submission guarantees for the retained GPU workers."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import run_modern_bfcl_training as pipeline


class TrainingScheduleTests(unittest.TestCase):
    def admitted(self,root):
        audit={'status':'frozen','all_requested_passes_complete':True,'source_role':'train_r1',
            'archive':{'full_oss_readback_verified':True},'pool_manifest_sha256':'a'*64,
            'pools':{'wake_r1':{'rows':182,'path':'/project/frozen-pools/wake_r1.jsonl'},'dorm_r1':{'rows':182}}}
        (root/'bfcl-step1-coordinator-status.json').write_text(json.dumps({'status':'frozen','pool_audit':audit}))
        return audit

    def test_incomplete_or_exhausted_collection_never_starts_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'dispatch') as submit:
                self.assertEqual(pipeline.advance()['status'],'waiting_for_admitted_R1_pool')
                (root/'bfcl-step1-coordinator-status.json').write_text(json.dumps({'status':'three_passes_exhausted_target_unmet','pool_audit':{}}))
                self.assertEqual(pipeline.advance()['status'],'R1_pool_admission_unmet_no_training')
                submit.assert_not_called()

    def test_equal_pool_and_verified_global_scan_required_before_any_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);audit=self.admitted(root);audit['pools']['dorm_r1']['rows']=181
            (root/'bfcl-step1-coordinator-status.json').write_text(json.dumps({'status':'frozen','pool_audit':audit}))
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'dispatch') as submit:
                with self.assertRaises(PermissionError):pipeline.advance()
                submit.assert_not_called()

    def test_pending_runs_use_only_idle_slots_and_existing_runs_are_not_repeated(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.admitted(root)
            (root/'bfcl-training-prepare-job.json').write_text('{}')
            old=root/'active-plan.json';old.write_text(json.dumps({'slot':1}))
            (root/'bfcl-training-m1-job.json').write_text(json.dumps({'plan':str(old)}))
            config={'passed':True,'pool_manifest':{'path':'/project/frozen-pools/pool-manifest.json','sha256':'a'*64},
                    'base_selection_sha256':'b'*64,'playbook_manifest':'book',
                    'jobs':{group:{'spec':group+'-spec','output':group+'-output'} for group in pipeline.ORDER if group!='text-playbook'}}
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'received',side_effect=[Path('prepared'),None]), \
                 patch.object(pipeline,'payload',return_value=config),patch.object(pipeline,'idle_slots',return_value=[1,4,5]), \
                 patch.object(pipeline,'capability',return_value={}),patch.object(pipeline,'dispatch',return_value=Path('new-plan')) as submit:
                state=pipeline.advance()
                self.assertEqual([call.args[0] for call in submit.call_args_list],[4,5])
                self.assertEqual([call.kwargs['spec']['group'] for call in submit.call_args_list],['unanchored-kv','unanchored-lora'])
                self.assertIn('m1',state['running']);self.assertEqual(len(state['pending']),4)

    def test_failed_training_is_not_silently_resampled(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pointer=root/'pointer.json';pointer.write_text(json.dumps({'plan':str(root/'plan.json')}))
            with patch.object(pipeline,'collect',return_value={'exit_code':1,'full_oss_readback_verified':True}):
                with self.assertRaisesRegex(RuntimeError,'not automatically repeated'):pipeline.received(pointer)

    def test_failed_group_is_preserved_without_stopping_other_groups_or_resubmission(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.admitted(root)
            (root/'bfcl-training-prepare-job.json').write_text('{}')
            failed_plan=root/'failed-m1-plan.json';failed_plan.write_text(json.dumps({'slot':1}))
            (root/'bfcl-training-m1-job.json').write_text(json.dumps({'plan':str(failed_plan)}))
            config={'passed':True,'pool_manifest':{'path':'/project/frozen-pools/pool-manifest.json','sha256':'a'*64},
                'base_selection_sha256':'b'*64,'playbook_manifest':'book',
                'jobs':{g:{'spec':g+'-spec','output':g+'-output'} for g in pipeline.ORDER if g!='text-playbook'}}
            failed=pipeline.FailedRun(failed_plan,{'exit_code':1,'archive_sha256':'c'*64,'full_oss_readback_verified':True})
            with patch.object(pipeline,'LOCAL',root),patch.object(pipeline,'received',side_effect=[Path('prepared'),failed]), \
                 patch.object(pipeline,'payload',return_value=config),patch.object(pipeline,'idle_slots',return_value=[]), \
                 patch.object(pipeline,'dispatch') as submit:
                state=pipeline.advance()
                self.assertEqual(state['status'],'R1_training_running_with_failed_groups')
                self.assertIn('m1',state['failed']);self.assertNotIn('m1',state['pending'])
                self.assertEqual(len(state['pending']),6);submit.assert_not_called()
