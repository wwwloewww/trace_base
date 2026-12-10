"""Bindings for fixed final checkpoints and the single paired blind release."""
import re
from .benchmark_data import FINAL_GROUPS

KINDS={'Bare':'bare','Text Playbook':'playbook','Unanchored KV':'kv','Unanchored LoRA':'lora',
       'Offline SFT KV':'kv','Offline SFT LoRA':'lora','Dormant LoRA':'lora','Dormant KV M1':'kv','Dormant KV M2':'kv'}


def valid_sha(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def validate_registry(final,*,benchmark,base_sha,split_sha):
    if benchmark not in {'bfcl','deepplanning'}:raise ValueError('Unknown final benchmark')
    required=set(FINAL_GROUPS);skip=final.get('m2_skip')
    from .bfcl_admission import r2_minimum
    threshold=r2_minimum(benchmark,amendment=final.get('admission_amendment'),split_sha=split_sha)
    if skip:
        count=skip.get('strict_r2_wake_count')
        if (type(count) is not int or not 0<=count<threshold
                or not valid_sha(skip.get('collection_receipt_sha256'))):raise PermissionError('Invalid predefined R2 skip proof')
        required.remove('Dormant KV M2')
    groups=final.get('groups',{})
    if (not isinstance(groups,dict) or set(groups)!=required or final.get('all_final_checkpoints_frozen') is not True
            or final.get('base_selection_sha256')!=base_sha or final.get('split_sha256')!=split_sha):
        raise PermissionError('All required final groups must be frozen under the same base and split')
    for name,entry in groups.items():
        if entry.get('kind')!=KINDS[name] or not valid_sha(entry.get('sha256')):
            raise PermissionError('Wrong final group carrier or fingerprint')
        if entry['kind']=='bare' and entry['sha256']!=base_sha:raise PermissionError('Bare group is not the frozen base')
        if entry['kind'] in {'kv','lora'} and entry.get('final_checkpoint_only') is not True:
            raise PermissionError('Intermediate checkpoints cannot enter final evaluation')
        if entry['kind']=='playbook':
            if entry.get('budget_exception') is not None:
                from .benchmark_playbook import validate_playbook_exception
                if benchmark!='bfcl':raise PermissionError('BFCL Playbook exception cannot change another benchmark')
                validate_playbook_exception(entry['budget_exception'],source_cache_sha256=entry.get('source_cache_sha256'),
                    pool_sha256=final.get('r1_pool_manifest_sha256'),base_sha256=base_sha,split_sha256=split_sha)
                if entry.get('rule_count')!=12 or entry.get('token_count')!=354 or entry.get('generation_calls')!=1:
                    raise PermissionError('Approved playbook exact count or single-generation provenance changed')
            elif not 10<=entry.get('rule_count',0)<=15 or not 400<=entry.get('token_count',0)<=600:
                raise PermissionError('Playbook violates its frozen rule/token budget')
    return groups


def validate_release(release,registry,*,registry_sha,split_sha):
    if (release.get('final_manifest_sha256')!=registry_sha or release.get('split_sha256')!=split_sha
            or release.get('all_final_checkpoints_frozen') is not True or release.get('dev_engineering_checks_passed') is not True
            or release.get('final_groups')!={k:v['sha256'] for k,v in registry['groups'].items()}
            or release.get('m2_skip')!=registry.get('m2_skip')
            or release.get('admission_amendment')!=registry.get('admission_amendment')):
        raise PermissionError('Blind release must bind the exact complete final registry and dev acceptance')
