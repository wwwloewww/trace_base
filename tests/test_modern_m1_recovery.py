import copy
import pytest
from scripts.modern_recover_m1 import recovery_spec


def test_resource_recovery_changes_only_output_and_records_failed_attempt():
    original={'benchmark':'bfcl','group':'m1','output':'/project/m1',
        'pool_manifest':{'sha256':'ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c'},
        'base_selection':{'sha256':'265a621ae153ebb0a708e8252beff9bd5c7fcdd4b12da4667441f7d3cb66ed06'}}
    saved=copy.deepcopy(original)
    proof={'failed_control_receipt':{'exit_code':1,'full_oss_readback_verified':True,
        'archive_sha256':'f5d1ab5603a104f05bd55989ea83c24a818b7b023252f41d3cd107063edfb36f'},
        'failed_partial_archive':{'full_oss_readback_verified':True,
        'sha256':'c1a5e4428c720a7941f6653727a6294c1bfb2a5c5186c399507f6cf5e2d5ebfa'}}
    result=recovery_spec(original,'a'*64,proof)
    assert original==saved and result['output']=='/project/m1-oom-recovery-v2'
    assert {k:v for k,v in result.items() if k not in ('output','infrastructure_recovery')}=={k:v for k,v in original.items() if k!='output'}
    assert result['infrastructure_recovery']['restart_from_initialization'] is True
    bad=copy.deepcopy(proof);bad['failed_partial_archive']['full_oss_readback_verified']=False
    with pytest.raises(PermissionError):recovery_spec(original,'a'*64,bad)
