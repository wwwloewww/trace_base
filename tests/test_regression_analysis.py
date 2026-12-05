import copy
import unittest
from trace_base.regression_analysis import validate_pair, validate_analysis, validate_feedback_schedules

class RegressionAnalysisTests(unittest.TestCase):
    def test_new_feedback_accepts_only_development_schedules(self):
        dev = {'config_hash': 'c', 'split': 'validation'}
        validate_feedback_schedules([dev, dev], 'c')
        for split in ('train_diagnose', 'train_demo', 'test'):
            with self.assertRaises(ValueError):
                validate_feedback_schedules([dev, {**dev, 'split': split}], 'c')
        with self.assertRaises(ValueError):
            validate_feedback_schedules([dev, dev], 'other')

    def test_only_matched_training_pairs_are_accepted(self):
        identity = {'model_id':'student','max_context':'model','module_ids':[], 'use_prompt':False}
        trajectory = {'task_id':'1','seed':101,'split':'train_diagnose','producer_role':'student',
                      'mock':False,'benchmark_score':1,'terminal_status':'completed',
                      'validation_errors':[],'producer_identity':identity,'trajectory_id':'bare'}
        bare = {'trajectory':trajectory,'episode':{'identity':{'simulator':'s','judge':'j','manifest_hash':'m','limits':{}}}}
        candidate = copy.deepcopy(bare)
        candidate['trajectory'].update(trajectory_id='candidate',producer_identity={**identity,'module_ids':['a'],'use_prompt':True})
        self.assertEqual(len(validate_pair(bare,candidate,'1',101,{'1'},'a')),2)
        for status in ('model_error', 'truncated'):
            failed = copy.deepcopy(candidate)
            failed['trajectory'].update(terminal_status=status, benchmark_score=0,
                                        validation_errors=['ValueError'] if status == 'model_error' else [])
            self.assertEqual(len(validate_pair(bare,failed,'1',101,{'1'},'a')),2)
            failed['trajectory']['benchmark_score'] = 1
            with self.assertRaises(ValueError):validate_pair(bare,failed,'1',101,{'1'},'a')
        infrastructure = copy.deepcopy(candidate)
        infrastructure['trajectory'].update(terminal_status='environment_error', benchmark_score=0)
        with self.assertRaises(ValueError):validate_pair(bare,infrastructure,'1',101,{'1'},'a')
        for field,value in [('split','validation'),('seed',102),('benchmark_score',None)]:
            changed=copy.deepcopy(candidate);changed['trajectory'][field]=value
            with self.assertRaises(ValueError):validate_pair(bare,changed,'1',101,{'1'},'a')
        changed=copy.deepcopy(candidate);changed['trajectory']['producer_identity']['max_context']=16384
        with self.assertRaises(ValueError):validate_pair(bare,changed,'1',101,{'1'},'a')
    def test_findings_cannot_cite_unavailable_evidence(self):
        finding={k:'text' for k in ['observation','hypothesis','knowledge_package_change',
                 'demonstration_generation_change','demonstration_screening_requirement','preservation_requirement']}
        finding.update(evidence_trajectory_ids=['unknown'],causal_status='observed_behavior_not_proven_cause')
        with self.assertRaises(ValueError):validate_analysis({'summary':'s','findings':[finding],'uncertainties':[]},[{'trajectory_id':'actual'}])
