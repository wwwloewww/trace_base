import unittest
from trace_base.checkpoint_selection import DevCheckpointSelector


class CheckpointSelection(unittest.TestCase):
    def rows(self,success):
        return [{'task_id':'0','seed':101,'success':success,'infrastructure_error':False},
                {'task_id':'1','seed':101,'success':False,'infrastructure_error':False}]

    def test_incomplete_or_infrastructure_cannot_drive_early_stop(self):
        selector=DevCheckpointSelector(frozenset({('0',101),('1',101)}))
        with self.assertRaises(ValueError):selector.update(1,self.rows(True)[:1],split='validation',checkpoint_sha256='a'*64)
        bad=self.rows(True);bad[0]['infrastructure_error']=True
        with self.assertRaises(ValueError):selector.update(1,bad,split='validation',checkpoint_sha256='a'*64)
        with self.assertRaises(ValueError):selector.update(1,self.rows(True),split='independent_test',checkpoint_sha256='a'*64)
        self.assertEqual(selector.history,[])

    def test_ties_keep_earliest_and_patience_resets_on_improvement(self):
        selector=DevCheckpointSelector(frozenset({('0',101),('1',101)}),patience=2)
        selector.update(1,self.rows(False),split='validation',checkpoint_sha256='a'*64)
        selector.update(2,self.rows(False),split='validation',checkpoint_sha256='b'*64)
        result=selector.update(3,self.rows(True),split='validation',checkpoint_sha256='c'*64)
        self.assertFalse(result['stop'])
        selector.update(4,self.rows(True),split='validation',checkpoint_sha256='d'*64)
        result=selector.update(5,self.rows(False),split='validation',checkpoint_sha256='e'*64)
        self.assertTrue(result['stop']);self.assertEqual(result['best_step'],3)


if __name__=='__main__':unittest.main()
