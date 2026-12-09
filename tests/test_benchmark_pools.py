import unittest
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from dormant_kv.benchmark_pools import balanced_dorm,branch_candidates


class PoolIsolationTests(unittest.TestCase):
    def test_R1_rejects_old_history_determinism_before_loading_any_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);gate=root/'gate.json'
            gate.write_text(json.dumps({'passed':True,'history_protocol':'history-clean-v1',
                'actual_rollout_determinism':{'passed':True,'real_model_rollouts':40,'grading_flips':0}}))
            for name in ['modern_collect_bfcl.py','modern_eval_bfcl_bare.py']:
                script=Path(__file__).resolve().parents[1]/'scripts'/name
                result=subprocess.run([sys.executable,str(script),'--prerequisites',str(gate),
                    '--code-root',directory,'--shard','0','--shards','5'],capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('full valid Step 0 gate',result.stderr)

    def test_development_never_enters_pool(self):
        for role in ['dev','test']:
            with self.assertRaises(PermissionError):branch_candidates({},None,source_split=role,root_success=False,source_sha256='x')

    def test_round_two_cannot_borrow_round_one_caches_or_unapproved_seed_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);gate=root/'gate.json'
            gate.write_text(json.dumps({'passed':True,'history_protocol':'history-clean-v1',
                'actual_rollout_determinism':{'passed':True,'run_tag':'history-clean-v1','real_model_rollouts':40,'grading_flips':0}}))
            script=Path(__file__).resolve().parents[1]/'scripts/modern_collect_bfcl.py'
            for extra in [[],['--smoke-cache',directory],['--reflection-pass','1']]:
                result=subprocess.run([sys.executable,str(script),'--prerequisites',str(gate),'--code-root',directory,
                    '--shard','0','--shards','5','--round','2',*extra],capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('R2 needs its fixed M1 parent',result.stderr)

    def test_dorm_is_exact_balanced_and_disjoint(self):
        def row(task,label):return {'task_id':task,'prompt_sha256':task,'action_class':label,
            'teacher_input_ids':[1],'student_input_ids':[1],'teacher_prompt':'same','student_prompt':'same',
            'source_split':'train_r1','strict_branch_success':True,'root_success':False}
        wake=[row('w'+str(i),'tool') for i in range(4)]
        candidates=[row('t'+str(i),'tool') for i in range(5)]+[row('n'+str(i),'clarification_or_final') for i in range(5)]+wake
        selected=balanced_dorm(wake,candidates+candidates)
        self.assertEqual(len(selected),4)
        self.assertEqual(sum(r['action_class']=='tool' for r in selected),2)
        self.assertFalse({r['task_id'] for r in selected}&{r['task_id'] for r in wake})
        self.assertEqual(selected,balanced_dorm(wake,list(reversed(candidates))))
        bad=row('bad','tool');bad['teacher_input_ids']=[2]
        with self.assertRaises(ValueError):balanced_dorm(wake,candidates+[bad])


if __name__=='__main__':unittest.main()
