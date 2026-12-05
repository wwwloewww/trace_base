import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_student_behaviors import summarize


class StudentBehaviorTests(unittest.TestCase):
    def test_matched_pairs_only_and_na_is_not_success(self):
        def row(task,arm,verdict):
            return {'status':'evaluated','task_id':task,'seed':101,'arm':arm,
                    'benchmark_score':0,'judgment':{'checks':[{'name':'check','verdict':verdict}]}}
        rows = [row('1','bare','FAIL'),row('1','prompt','PASS'),
                row('2','bare','NA'),row('2','prompt','PASS'),row('3','bare','PASS')]
        result = summarize(rows,{'checks':{'check':[]}})
        self.assertEqual(result['matched_pairs'],2)
        c=result['checks']['check']
        self.assertEqual((c['both_applicable'],c['wins'],c['losses']),(1,1,0))
        self.assertEqual(c['arms']['bare']['applicable'],1)
        self.assertEqual(c['arms']['bare']['pass_rate'],0)
        self.assertEqual(result['benchmark']['prompt']['rate'],0)
