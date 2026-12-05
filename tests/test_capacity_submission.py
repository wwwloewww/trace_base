from datetime import datetime, timedelta, timezone
import importlib.util
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch


class SubmissionAuditTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('submit_capacity_fixture', 'scripts/submit_capacity_probe.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.audit = dict(checked_at=datetime.now(timezone.utc).isoformat(), submission_ready=True,
            gpu_type='L20', group='fixture', region='zhangbei', pool_source='fixture-pool',
            quota_source='fixture-quota', occupancy_source='fixture-jobs',
            selection_reason='single microbatch', demand_source='fixture-demand',
            pool_available=1, personal_remaining=1, group_remaining=1,
            cards=1, group_membership_verified=True)

    def test_prompt_plan_routes_real_training_without_submitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit = root / 'audit.json'
            audit.write_text(json.dumps(self.audit))
            descriptor = {'input_id': 'a' * 64, 'files': {}}
            argv = ['submit_capacity_probe.py', '--audit', str(audit),
                '--config', 'configs/pilot_16k_qwen4_xhigh.toml', '--mode', 'prompt',
                '--training-inputs', str(root / 'inputs'), '--training-mode', 'train',
                '--training-seed', '29', '--name', 'trace-prompt-fixture',
                '--receipt', str(root / 'receipt.json')]
            output = io.StringIO()
            with patch('sys.argv', argv), \
                    patch('trace_base.training_transport.describe_training_export', return_value=descriptor), \
                    patch.object(self.module.subprocess, 'check_output', side_effect=['a' * 40, '']), \
                    patch.object(self.module.urllib.request, 'build_opener') as network, \
                    redirect_stdout(output):
                self.assertEqual(self.module.main(), 0)
            network.assert_not_called()
            self.assertFalse((root / 'receipt.json').exists())
            plan = json.loads(output.getvalue())
            self.assertEqual(plan['status'], 'prepared_not_submitted')
            self.assertEqual(plan['phase'], 'candidates')
            self.assertEqual(plan['training_inputs'], descriptor)
            payload = plan['payload_without_capabilities']
            self.assertEqual(payload['entryFile'], 'scripts/aispace_prompt_training.py')
            args = shlex.split(payload['trainingExtParams'])
            self.assertEqual(args[args.index('--mode') + 1], 'train')
            self.assertEqual(args[args.index('--seed') + 1], '29')
            self.assertTrue(plan['result_object'].endswith('/prompt-training/trace-prompt-fixture.tgz'))
            self.assertNotIn('--capabilities-b64', args)

    def test_fresh_authorized_single_gpu_and_missing_evidence(self):
        self.module.validate_audit(self.audit)
        for change in ({'pool_available': 0}, {'personal_remaining': 0}, {'group_remaining': 0},
                       {'cards': 2}, {'group_membership_verified': False}, {'quota_source': ''},
                       {'submission_ready': False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.module.validate_audit({**self.audit, **change})

    def test_candidate_plan_routes_prompt_validation_without_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit = root / 'audit.json'
            audit.write_text(json.dumps(self.audit))
            descriptor = {'artifact_id': 'a' * 64, 'tensor_sha256': 'b' * 64, 'files': {}}
            argv = ['submit_capacity_probe.py', '--audit', str(audit), '--mode', 'student',
                    '--candidate-prompt', str(root / 'training'), '--controller-dir', str(root / 'controller'),
                    '--name', 'trace-capacity-candidate-test', '--receipt', str(root / 'receipt.json')]
            output = io.StringIO()
            with patch('sys.argv', argv), \
                    patch('trace_base.prompt_artifact.describe_candidate_prompt', return_value=descriptor), \
                    patch.object(self.module.subprocess, 'check_output', side_effect=['a' * 40, '']), \
                    patch.object(self.module.urllib.request, 'build_opener') as network, \
                    redirect_stdout(output):
                self.assertEqual(self.module.main(), 0)
            network.assert_not_called()
            plan = json.loads(output.getvalue())
            self.assertEqual(plan['phase'], 'candidates')
            self.assertEqual(plan['candidate_prompt'], descriptor)
            self.assertEqual(plan['payload_without_capabilities']['entryFile'], 'scripts/aispace_student_rpc.py')
            self.assertFalse((root / 'receipt.json').exists())

    def test_stale_or_future_observation_cannot_authorize_submission(self):
        for delta in (-901, 30):
            checked = (datetime.now(timezone.utc) + timedelta(seconds=delta)).isoformat()
            with self.assertRaisesRegex(ValueError, 'fresh'):
                self.module.validate_audit({**self.audit, 'checked_at': checked})

    def test_user_dashboard_policy_does_not_invent_remaining_quota(self):
        audit = {**self.audit, 'availability_policy': 'dashboard_available',
                 'policy_source': 'User explicitly directs dashboard availability',
                 'personal_remaining': None, 'group_remaining': None}
        self.module.validate_audit(audit)
        for change in ({'pool_available': 0}, {'policy_source': ''},
                       {'availability_policy': 'unknown'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.module.validate_audit({**audit, **change})
