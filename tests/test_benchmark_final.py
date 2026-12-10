import copy
import unittest
from dormant_kv.benchmark_final import KINDS,validate_registry,validate_release


class FrozenFinalTests(unittest.TestCase):
    def registry(self):
        groups={name:{'kind':kind,'sha256':('1' if kind=='bare' else '2')*64,
            'final_checkpoint_only':True,'rule_count':12,'token_count':500} for name,kind in KINDS.items()}
        return {'groups':groups,'all_final_checkpoints_frozen':True,'base_selection_sha256':'1'*64,'split_sha256':'3'*64}

    def test_no_partial_or_intermediate_final_matrix(self):
        record=self.registry();validate_registry(record,benchmark='bfcl',base_sha='1'*64,split_sha='3'*64)
        for change in ['missing','intermediate','carrier','oversize_playbook']:
            bad=copy.deepcopy(record)
            if change=='missing':del bad['groups']['Dormant LoRA']
            elif change=='intermediate':bad['groups']['Dormant KV M1']['final_checkpoint_only']=False
            elif change=='carrier':bad['groups']['Offline SFT KV']['kind']='lora'
            else:bad['groups']['Text Playbook']['token_count']=601
            with self.assertRaises(PermissionError):validate_registry(bad,benchmark='bfcl',base_sha='1'*64,split_sha='3'*64)

    def test_predefined_M2_skip_is_available_only_below_the_R2_threshold(self):
        record=self.registry();del record['groups']['Dormant KV M2']
        record['m2_skip']={'strict_r2_wake_count':39,'collection_receipt_sha256':'4'*64}
        validate_registry(record,benchmark='bfcl',base_sha='1'*64,split_sha='3'*64)
        record['m2_skip']['strict_r2_wake_count']=40
        with self.assertRaises(PermissionError):validate_registry(record,benchmark='bfcl',base_sha='1'*64,split_sha='3'*64)

    def test_release_binds_every_artifact_and_the_actual_registry(self):
        record=self.registry();release={'final_manifest_sha256':'4'*64,'split_sha256':'3'*64,
            'all_final_checkpoints_frozen':True,'dev_engineering_checks_passed':True,
            'final_groups':{name:value['sha256'] for name,value in record['groups'].items()}}
        validate_release(release,record,registry_sha='4'*64,split_sha='3'*64)
        for change in ['artifact','registry','dev']:
            bad=copy.deepcopy(release)
            if change=='artifact':bad['final_groups']['Dormant KV M1']='5'*64
            elif change=='registry':bad['final_manifest_sha256']='5'*64
            else:bad['dev_engineering_checks_passed']=False
            with self.assertRaises(PermissionError):validate_release(bad,record,registry_sha='4'*64,split_sha='3'*64)

    def test_354_token_exception_is_bound_to_one_pool_base_split_and_cache(self):
        from dormant_kv.benchmark_playbook import PLAYBOOK_BUDGET_EXCEPTION as e
        record=self.registry();record.update(base_selection_sha256=e['base_selection_sha256'],
            split_sha256=e['split_sha256'],r1_pool_manifest_sha256=e['source_pool_manifest_sha256'])
        record['groups']['Bare']['sha256']=e['base_selection_sha256']
        entry=record['groups']['Text Playbook'];entry.update(budget_exception=e,source_cache_sha256=e['source_cache_sha256'],
            token_count=354,rule_count=12,generation_calls=1)
        validate_registry(record,benchmark='bfcl',base_sha=e['base_selection_sha256'],split_sha=e['split_sha256'])
        for key,value in [('token_count',355),('generation_calls',2),('source_cache_sha256','0'*64)]:
            bad=copy.deepcopy(record);bad['groups']['Text Playbook'][key]=value
            with self.assertRaises(PermissionError):validate_registry(bad,benchmark='bfcl',base_sha=e['base_selection_sha256'],split_sha=e['split_sha256'])
