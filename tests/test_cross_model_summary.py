"""Paired statistics and action-loop definitions used by the fixed final report."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from summarize_cross_model import holm,metrics,paired

def episode(actions,success=False):
    return {'success':success,'turns':[{'action':a,'admissible':a is not None,'state':{'initial':1}} for a in actions]}

class SummaryTests(unittest.TestCase):
    def test_holm_monotonic_in_sorted_p_and_returned_in_original_order(self):
        self.assertEqual(holm([.04,.001,.2,.01]),[.08,.004,.2,.03])

    def test_navigation_loops_and_interaction_counts(self):
        rows=[episode(['go to a','go to b']*3+['take apple','put apple']),episode(['go to a']*5+['cool apple','heat apple'])]
        m=metrics(rows);self.assertEqual(m['alternating_go_ge6'],1);self.assertEqual(m['consecutive_go_ge5'],2)
        self.assertEqual(m['interaction_counts'],dict(take=1,put=1,cool=1,heat=1));self.assertAlmostEqual(m['go_share'],11/15)

    def test_mcnemar_exact_and_paired_ci(self):
        ids=list(range(8));a={i:episode(['take a'],True) for i in ids};b={i:episode(['take a'],False) for i in ids}
        r=paired(a,b,ids);self.assertEqual((r['wins'],r['losses']),(8,0));self.assertEqual(r['mcnemar_exact_two_sided_p'],2/256)
        self.assertEqual(r['ci95'],[1.,1.]);self.assertEqual(paired(a,a,ids)['mcnemar_exact_two_sided_p'],1.)

    def test_wrong_initial_environment_refuses_pairing(self):
        a={0:episode(['take a'])};b={0:episode(['take a'])};b[0]['turns'][0]['state']={'other':1}
        with self.assertRaises(AssertionError):paired(a,b,[0])

if __name__=='__main__':unittest.main()
