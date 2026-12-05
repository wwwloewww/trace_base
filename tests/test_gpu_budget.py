from pathlib import Path
import tempfile
import unittest

from trace_base.cli import load_config
from trace_base.gpu_budget import reserve_job, bind_job, reconcile_job, settle_training_estimate
from trace_base.storage import Store


class GPUBudgetTests(unittest.TestCase):
    def test_estimates_preserve_unknown_billing_and_reject_running_jobs(self):
        reserve_job(self.store, 'estimated', phase='diagnosis', cards=1,
            allocation_seconds=7200, code_commit='a'*40, gpu_type='3090')
        bind_job(self.store, 'estimated', training_job_id=456)
        receipt = {'modelTrainingJobId':456,'jobStatus':'RUNNING',
                   'trainingStartTime':'2026-11-27 12:00:00','trainingEndTime':None}
        with self.assertRaises(ValueError):
            settle_training_estimate(self.store,'estimated',receipt,evidence='fixture')
        receipt.update(jobStatus='COMPLETED',trainingEndTime='2026-11-27 12:10:00')
        record=settle_training_estimate(self.store,'estimated',receipt,evidence='fixture')
        self.assertEqual(record['estimated_gpu_seconds'],1200)
        self.assertIn('not_billing',self.store.usage()['gpu_accounting'])
        self.assertEqual(self.store.stage('gpu:estimated:plan')['allocation_seconds'],7200)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(Path(self.temp.name) / 'ledger.sqlite', load_config('configs/pilot.toml'), True)
        self.addCleanup(self.store.db.close)
        reserve_job(self.store, 'test', phase='smoke', cards=2, allocation_seconds=60,
                    code_commit='a' * 40, gpu_type='L20')
        self.args = dict(training_job_id=123, status='COMPLETED', allocated_cards=2,
                         allocation_start='2026-11-26T20:00:00+08:00',
                         allocation_end='2026-11-26T20:00:30.1+08:00', evidence='fixture-allocation.json')

    def test_unknown_submission_stays_reserved_and_cannot_replay(self):
        with self.assertRaisesRegex(ValueError, 'already exists'):
            reserve_job(self.store, 'test', phase='smoke', cards=2, allocation_seconds=60,
                        code_commit='a' * 40, gpu_type='L20')
        with self.assertRaisesRegex(ValueError, 'receipt identity'):
            reconcile_job(self.store, 'test', **self.args)
        self.assertEqual(self.store.usage()['charged_or_reserved']['gpu_seconds'], 120)
        self.assertEqual(self.store.usage()['pending_reservations'], 1)

    def test_terminal_settlement_is_idempotent_and_overrun_blocks(self):
        bind_job(self.store, 'test', training_job_id=123)
        with self.assertRaisesRegex(ValueError, 'terminal'):
            reconcile_job(self.store, 'test', **{**self.args, 'status': 'RUNNING'})
        for _ in range(2):
            reconcile_job(self.store, 'test', **self.args)
        self.assertEqual(self.store.usage()['charged_or_reserved']['gpu_seconds'], 62)
        reserve_job(self.store, 'over', phase='smoke', cards=1, allocation_seconds=1,
                    code_commit='a' * 40, gpu_type='L20')
        bind_job(self.store, 'over', training_job_id=123)
        with self.assertRaisesRegex(ValueError, 'actual usage recorded'):
            reconcile_job(self.store, 'over', **self.args)
        self.assertEqual(self.store.usage()['overruns'], 1)
        with self.assertRaisesRegex(ValueError, 'overrun'):
            reserve_job(self.store, 'next', phase='smoke', cards=1, allocation_seconds=1,
                        code_commit='a' * 40, gpu_type='L20')
