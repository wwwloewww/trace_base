import unittest
from trace_base.diagnosis import aggregate


class Diagnosis(unittest.TestCase):
    def test_na_denominators_are_not_total_population(self):
        outcomes = {'f1': False, 'f2': False, 'f3': False, 'p1': True, 'p2': True}
        labels = {'f1': 'LACKING', 'f2': 'PRESENT', 'f3': 'NA', 'p1': 'PRESENT', 'p2': 'NA'}
        result = aggregate([labels] * 10, outcomes)
        self.assertAlmostEqual(result['runs'][0]['coverage'], 1 / 3)
        self.assertAlmostEqual(result['runs'][0]['gap'], 0.5)
        self.assertTrue(result['selected'])

    def test_missing_labels_are_errors(self):
        with self.assertRaises(ValueError):
            aggregate([{'f': 'LACKING'}] * 10, {'f': False, 'p': True})

    def test_no_applicable_successes_is_insufficient(self):
        result = aggregate([{'f': 'LACKING', 'p': 'NA'}] * 10, {'f': False, 'p': True})
        self.assertFalse(result['selected'])
        self.assertEqual(result['runs'][0]['status'], 'insufficient_evidence')

    def test_consistency_requires_eight_actual_passing_runs(self):
        good = {'f': 'LACKING', 'p': 'PRESENT'}
        bad = {'f': 'LACKING', 'p': 'LACKING'}
        outcomes = {'f': False, 'p': True}
        self.assertFalse(aggregate([good] * 7 + [bad] * 3, outcomes)['selected'])
        self.assertTrue(aggregate([good] * 8 + [bad] * 2, outcomes)['selected'])
