import copy
import pytest
from scripts.run_modern_bfcl_dev import SHARDS,validate_reports


def test_dev_shards_require_complete_ordered_role_and_artifact_provenance():
    tasks=[f'identity-{i}'for i in range(120)]
    reports=[{'passed':True,'group':'Bare','role':'dev','shard':s,'shards':SHARDS,
        'artifact_sha256':'a'*64,'final_manifest_sha256':'b'*64,'split_sha256':'c'*64,
        'paid_API_requests':0,'chunks':[{'full_oss_readback_verified':True}],
        'tasks':len(tasks[s::SHARDS]),'rows':[{'task_id':t,'success':False}for t in tasks[s::SHARDS]]}for s in range(SHARDS)]
    def check(rows):return validate_reports(rows,group='Bare',artifact_sha='a'*64,final_sha='b'*64,split_sha='c'*64,task_ids=tasks)
    assert len(check(reports))==120
    assert len(check([reports[0],*([None]*7)]))==15
    for key,value in [('role','test'),('artifact_sha256','d'*64),('paid_API_requests',1),('rows',reports[0]['rows'][::-1])]:
        bad=copy.deepcopy(reports);bad[0][key]=value
        with pytest.raises(ValueError):check(bad)
    bad=copy.deepcopy(reports);bad[0]['chunks'][0]['full_oss_readback_verified']=False
    with pytest.raises(ValueError):check(bad)
