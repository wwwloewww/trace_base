import copy
import pytest
from scripts.run_modern_bfcl_dev import SHARDS,validate_reports
from scripts.modern_eval_bfcl_final import persist_case,visible_bytes,cached_case
from unittest.mock import patch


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


def test_case_rename_visibility_retry_does_not_rewrite_or_regenerate(tmp_path):
    import json
    path=tmp_path/'case.json';value={'success':False};writes=[];reads=[]
    def writer(p,v):writes.append(v)
    def read(p):
        reads.append(p)
        if len(reads)<3:raise FileNotFoundError(p)
        return (json.dumps(value,ensure_ascii=False)+'\n').encode()
    with patch.object(type(path),'read_bytes',read),patch('scripts.modern_eval_bfcl_final.time.sleep'):
        assert len(persist_case(path,value,writer))==64
    assert len(writes)==1 and len(reads)==3


def test_visibility_waits_for_full_expected_bytes_without_rewriting(tmp_path):
    path=tmp_path/'case.json'
    with patch.object(type(path),'read_bytes',side_effect=[b'',b'stale',b'complete']),patch('scripts.modern_eval_bfcl_final.time.sleep'):
        assert visible_bytes(path,expected=b'complete')==b'complete'
    with patch.object(type(path),'read_bytes',return_value=b'stale'),patch('scripts.modern_eval_bfcl_final.time.sleep'):
        with pytest.raises(ValueError):visible_bytes(path,expected=b'complete',attempts=2)


def test_cache_reads_object_even_when_exists_metadata_is_false(tmp_path):
    path=tmp_path/'case.json';path.write_bytes(b'{"cached": true}')
    with patch.object(type(path),'exists',return_value=False):
        assert cached_case(path)==b'{"cached": true}'
