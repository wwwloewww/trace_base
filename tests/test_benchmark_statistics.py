import unittest
import math
from dormant_kv.benchmark_statistics import exact_mcnemar,paired_binary,paired_score,holm_frozen_family


class PairedStatisticsTests(unittest.TestCase):
    def test_exact_small_binary_and_ties(self):
        result=exact_mcnemar([1]*4,[0]*4)
        self.assertEqual(result,{'wins':4,'losses':0,'ties':0,'mcnemar_exact_two_sided_p':.125})
        self.assertEqual(exact_mcnemar([1,0],[1,0])['mcnemar_exact_two_sided_p'],1)
        with self.assertRaises(ValueError):exact_mcnemar([.5],[0])

    def test_paired_bootstrap_preserves_direction_and_pairing(self):
        a=[1,1,0,1,0,1];b=[0,1,1,0,0,1]
        forward=paired_binary(a,b,replicates=1000);backward=paired_binary(b,a,replicates=1000)
        self.assertEqual(forward['wins'],backward['losses'])
        self.assertEqual(forward['success_difference'],-backward['success_difference'])
        self.assertAlmostEqual(forward['ci95'][0],-backward['ci95'][1])
        self.assertAlmostEqual(forward['ci95'][1],-backward['ci95'][0])
        self.assertEqual(paired_binary([1]*4,[0]*4,replicates=100)['ci95'],[1,1])

    def test_exact_programmatic_score_permutation(self):
        result=paired_score([.5]*4,[0]*4,replicates=100)
        self.assertEqual(result['paired_permutation_two_sided_p'],.125)
        self.assertEqual(result['score_difference'],.5)
        self.assertEqual(result['ci95'],[.5,.5])
        self.assertEqual(paired_score([.3,.8],[.3,.8],replicates=100)['paired_permutation_two_sided_p'],1)

    def test_frozen_family_keeps_predefined_unrun_comparisons(self):
        self.assertEqual(holm_frozen_family([.01,.04,None]),[.03,.08,None])
        with self.assertRaises(ValueError):holm_frozen_family([math.nan])

    def test_default_bootstrap_and_large_permutation_are_reproducible(self):
        binary=paired_binary([1,0],[0,1])
        self.assertEqual(binary['bootstrap_replicates'],20000);self.assertEqual(binary['bootstrap_seed'],17)
        candidate=[.8]*18;reference=[.2]*18
        first=paired_score(candidate,reference,replicates=1000)
        self.assertEqual(first,paired_score(candidate,reference,replicates=1000))
        self.assertIn('Monte Carlo',first['permutation_method'])
        self.assertGreaterEqual(first['paired_permutation_two_sided_p'],1/1001)
