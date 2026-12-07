"""Infrastructure recovery must preserve completed tasks without duplicates."""
import json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_recovery import logical_done,logical_files
from cross_model_temp import LoadedLibraryTemporaryDirectory

def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

class RecoveryTests(unittest.TestCase):
    def test_mapped_library_file_survives_context_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            with LoadedLibraryTemporaryDirectory(dir=directory) as scratch:
                library=Path(scratch)/'libdownward.so';library.write_bytes(b'library mapping must retain its backing file')
            self.assertEqual(library.read_bytes(),b'library mapping must retain its backing file')

    def test_partial_and_recovery_form_exact_disjoint_original_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'failed';b=root/'recovery'
            write(a/'retrieval.json',{'exit_code':1,'full_oss_readback_verified':True,'archive_sha256':'old'})
            write(a/'plan.json',{'spec':{'items':['a','b']}});write(a/'retrieved/output/a.json',{'task_id':'a'})
            write(a/'partial-recovery.json',{'failure_class':'temporary_disk_quota','original_archive_sha256':'old','recovery_folders':['recovery']})
            self.assertFalse(logical_done(a));write(b/'retrieval.json',{'exit_code':0,'full_oss_readback_verified':True});write(b/'retrieved/output/b.json',{'task_id':'b'})
            self.assertTrue(logical_done(a));self.assertEqual(len(logical_files(a)),2)
            # The failed attempt is still a failure; logical coverage is separate.
            self.assertEqual(json.loads((a/'retrieval.json').read_text())['exit_code'],1)
            write(b/'retrieved/output/duplicate.json',{'task_id':'a'})
            with self.assertRaises(AssertionError):logical_done(a)

    def test_unregistered_failure_is_never_silently_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);write(p/'retrieval.json',{'exit_code':1,'full_oss_readback_verified':True})
            with self.assertRaises(RuntimeError):logical_done(p)

    def test_nested_repartition_resolves_unassigned_jobs_without_rewriting_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);parent=root/'original';child=root/'partial'
            for folder,sha,code,ids,completed in [(parent,'p',1,['a','b','c'],'a'),(child,'c',-15,['b','c'],'b')]:
                write(folder/'retrieval.json',{'exit_code':code,'full_oss_readback_verified':True,'archive_sha256':sha})
                write(folder/'plan.json',{'spec':{'items':ids}});write(folder/'retrieved/output/game.json',{'task_id':completed})
            write(parent/'partial-recovery.json',{'failure_class':'temporary_disk_quota','original_archive_sha256':'p','recovery_folders':['partial']})
            write(child/'partial-recovery.json',{'failure_class':'planned_repartition','original_archive_sha256':'c','recovery_jobs':['cross-b-collect-r1a-dyn-c-v1']})
            self.assertFalse(logical_done(parent))
            grand=root/'slot05-cross-b-collect-r1a-dyn-c-v1';write(grand/'plan.json',{'spec':{'items':['c']}})
            self.assertFalse(logical_done(parent));write(grand/'retrieval.json',{'exit_code':0,'full_oss_readback_verified':True});write(grand/'retrieved/output/game.json',{'task_id':'c'})
            self.assertTrue(logical_done(parent));self.assertEqual(len(logical_files(parent)),3)
            self.assertEqual(json.loads((child/'retrieval.json').read_text())['exit_code'],-15)

    def test_planned_handover_waits_for_its_explicit_repartition_registration(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);write(p/'retrieval.json',{'exit_code':-15,'full_oss_readback_verified':True})
            write(p/'retrieved/output/yielded-for-repartition.json',{'failure_class':'planned_repartition'})
            self.assertFalse(logical_done(p))

if __name__=='__main__':unittest.main()
