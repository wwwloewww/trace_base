import unittest

from trace_base.cli import load_config
from trace_base.evaluation import compare_validation, diagnostic_binary_summary


class DiagnosticStatisticsTests(unittest.TestCase):
    def test_exact_mcnemar_and_cluster_interval(self):
        before = [{'task_id': str(t), 'episode_seed': s, 'score': 0}
                  for t in range(2) for s in (101, 102, 103)]
        after = [{**r, 'score': 1} for r in before]
        result = diagnostic_binary_summary(before, after, ['0', '1'], [101, 102, 103])
        self.assertEqual(result['mcnemar_exact_two_sided_p'], .03125)
        self.assertEqual(result['paired_task_ci95'], [1, 1])
        self.assertEqual(result['wins'], 6)
        self.assertFalse(result['replicate_numeric_gate_pass'])

    def test_equal_totals_can_hide_flips(self):
        before = [{'task_id': str(t), 'episode_seed': 101, 'score': t % 2} for t in range(20)]
        after = [{**r, 'score': 1-r['score']} for r in before]
        result = diagnostic_binary_summary(before, after, [str(t) for t in range(20)], [101])
        self.assertEqual(result['delta'], 0)
        self.assertEqual(result['flip_rate'], 1)
        self.assertFalse(result['replicate_numeric_gate_pass'])

    def test_missing_or_nonbinary_cannot_be_scored(self):
        row = {'task_id': '0', 'episode_seed': 101, 'score': 0}
        with self.assertRaises(ValueError):
            diagnostic_binary_summary([row], [], ['0'], [101])
        with self.assertRaises(ValueError):
            diagnostic_binary_summary([row], [{**row, 'score': .5}], ['0'], [101])


class PairedValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config('configs/pilot.toml')
        self.tasks = [str(i) for i in range(20)]
        self.groups = {'target': self.tasks[:10], 'non_target': self.tasks[10:]}
        self.base = [{'task_id': t, 'episode_seed': s, 'score': .5}
                     for t in self.tasks for s in self.config['evaluation']['episode_seeds']]
        self.candidates = {seed: [{**row, 'score': .7 if row['task_id'] in self.groups['target'] else .5}
                                 for row in self.base] for seed in [17, 29, 43]}

    def compare(self):
        return compare_validation(self.base, self.candidates, self.tasks, self.groups, self.config)

    def test_pairing_and_shared_baseline_not_tripled(self):
        result = self.compare()
        self.assertTrue(result['statistical_thresholds_met'])
        self.assertTrue(result['stable_target_improvement'])
        self.assertEqual(result['baseline_unique_episodes'], 60)
        self.assertEqual(result['mean_over_training_seeds']['overall']['unique_tasks'], 20)
        self.assertAlmostEqual(result['mean_over_training_seeds']['target']['delta'], .2)

    def test_deployment_regression_and_missing_results_block_thresholds(self):
        for row in self.candidates[17]:
            if row['task_id'] in self.groups['non_target']:
                row['score'] = .3
        self.assertIn('regression:deployment_17:non_target', self.compare()['reasons'])
        self.candidates[17][0]['score'] = None
        with self.assertRaisesRegex(ValueError, 'cannot become zero'):
            self.compare()

    def test_incomplete_grid_and_small_groups(self):
        removed = self.candidates[29].pop()
        with self.assertRaisesRegex(ValueError, 'grid'):
            self.compare()
        self.candidates[29].append(removed)
        self.groups = {'target': self.tasks[:2], 'non_target': self.tasks[2:]}
        self.assertIn('insufficient_tasks:target', self.compare()['reasons'])
