import sys
import unittest
sys.path.insert(0,'scripts')
from summarize_diag_d2 import comparison

class StatisticsTests(unittest.TestCase):
    def test_exact_discordance_and_cluster_preservation(self):
        a={(str(t),s):0 for t in range(20) for s in (101,102,103)}
        b={k:int(k[0]=='0') for k in a}
        r=comparison(a,b,draws=1000)
        self.assertEqual(r['right_wins'],3)
        self.assertEqual(r['mcnemar_exact_two_sided_p'],.25)
        self.assertAlmostEqual(r['right_minus_left'],.05)
        self.assertEqual(r['task_cluster_bootstrap_95_ci'][0],0)
        self.assertEqual(comparison(a,a,draws=100)['task_cluster_bootstrap_95_ci'],[0,0])
    def test_missing_pairs_and_nonbinary_fail(self):
        with self.assertRaises(ValueError):comparison({('a',1):0},{})
        with self.assertRaises(ValueError):comparison({('a',1):0},{('a',1):.5})
