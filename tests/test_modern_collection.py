"""Run the collector's actual R1 control path without GPU or benchmark payloads."""
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import modern_collect_bfcl as collector
from modern_finalize_bfcl_pool import completed_status


class CollectionProvenanceTests(unittest.TestCase):
    def test_missing_index_recovers_exact_completed_case_without_rollout(self):
        with tempfile.TemporaryDirectory() as directory:
            scope=Path(directory);case=scope/'pass0/shard01-of-03/train_case/completed.json';case.parent.mkdir(parents=True)
            record={'task_id':'train_case','source_split':'train_r1','model_revision':'revision','reflection_pass':0,'strict_flip':False}
            case.write_text(json.dumps(record))
            actual,repair=completed_status(scope,0,'train_case',role='train_r1',revision='revision')
            self.assertEqual(actual,record);self.assertEqual(repair['model_calls'],0)
            self.assertEqual(repair['completed_case_sha256'],hashlib.sha256(case.read_bytes()).hexdigest())
            self.assertEqual(json.loads((scope/'status/pass0/train_case.json').read_text()),record)
            self.assertEqual(completed_status(scope,0,'absent_case',role='train_r1',revision='revision'),(None,None))

    def test_wrong_role_or_ambiguous_case_cannot_be_used_to_fabricate_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            scope=Path(directory);case=scope/'pass0/shard01-of-03/train_case/completed.json';case.parent.mkdir(parents=True)
            case.write_text(json.dumps({'task_id':'train_case','source_split':'train_r2','model_revision':'revision','reflection_pass':0}))
            with self.assertRaises(ValueError):completed_status(scope,0,'train_case',role='train_r1',revision='revision')
            other=scope/'pass0/shard00-of-01/train_case/completed.json';other.parent.mkdir(parents=True);other.write_bytes(case.read_bytes())
            with self.assertRaises(ValueError):completed_status(scope,0,'train_case',role='train_r2',revision='revision')
            self.assertFalse((scope/'status/pass0/train_case.json').exists())

    def test_r1_failed_episode_never_becomes_checkpoint_parent(self):
        # Exercise both a strict flip and a still-failed two-depth path. The
        # latter must also complete normally without a nonexistent M1 key.
        for succeeds in (True,False):
            with self.subTest(strict_flip=succeeds),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);base=root/'remote';data=base/'data/bfcl_v4_mt';data.mkdir(parents=True)
                split=data/'bfcl_v4_mt_split.json';split.write_text('{}')
                gate={'passed':True,'history_protocol':'history-clean-v1','model_revision':'revision','model':'fake','thinking':False,
                    'split_sha256':hashlib.sha256(split.read_bytes()).hexdigest(),
                    'actual_rollout_determinism':{'passed':True,'run_tag':'history-clean-v1','grading_flips':0,'real_model_rollouts':40}}
                gatefile=data/'base-selection.json';gatefile.write_text(json.dumps(gate));out=root/'out';out.mkdir()
                state={'turn':0,'text':'bad','messages':[],'tools':[],'execution_results':[]}
                failed={'success':False,'steps':[state],'grade':{'failure_turn':0,'error_type':'synthetic'}}
                branch={**failed,'success':succeeds};wake={'student_prompt':'x'};dorm={'student_prompt':'y'}
                class Policy:
                    def __init__(self,*args,**kwargs):pass
                    def generate(self,*args,**kwargs):return {'text':'use the observed tool correctly'}
                class Store:
                    def __init__(self,*args):pass
                    def load(self,*args):return [{'task':{'id':'synthetic_train'},'answer':{}}]
                def module(name,**attributes):
                    value=types.ModuleType(name);value.__dict__.update(attributes);return value
                modules={
                    'dormant_kv.benchmark_data':module('data',SealedTaskStore=Store),
                    'dormant_kv.benchmark_policy':module('policy',LocalBenchmarkPolicy=Policy),
                    'dormant_kv.benchmark_pools':module('pools',branch_candidates=lambda *a,**k:([dict(wake)],[dict(dorm)])),
                    'dormant_kv.bfcl_env':module('env',run_episode=lambda *a,**k:branch if 'prefix_steps' in k else failed,
                        official_grade=lambda *a:None,serializable_details=lambda x:x,visible_reply=lambda x:x),
                    'torch':module('torch',set_num_threads=lambda n:None)}
                def mapped(value):
                    return base if str(value)=='/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210' else Path(value)
                with patch.dict(sys.modules,modules),patch.object(collector,'Path',side_effect=mapped), \
                     patch.object(collector,'archive_chunk',return_value={'full_oss_readback_verified':True}), \
                     patch.dict('os.environ',{'TRACE_JOB_OUTPUT':str(out),'MODERN_COLLECTION_CHUNKS':'[{}]'}), \
                     patch.object(sys,'argv',['collect','--prerequisites',str(gatefile),'--code-root',str(root),'--shard','0','--shards','1']):
                    collector.main()
                receipt=json.loads((out/'collection-complete.json').read_text())
                self.assertTrue(receipt['passed']);self.assertIsNone(receipt['parent_artifact_sha256'])
                self.assertEqual(receipt['rows'][0]['strict_flip'],succeeds)
                self.assertNotIn('parent_artifact_sha256',receipt['rows'][0])
