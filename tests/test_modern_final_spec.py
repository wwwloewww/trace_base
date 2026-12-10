"""Synthetic metadata only: no checkpoint tensors or benchmark question bodies."""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch
import pytest
from scripts import modern_freeze_bfcl_finals as finalizer
from dormant_kv.bfcl_admission import AMENDMENT,AMENDMENT_SHA,MAIN4_SPLIT_SHA,ORIGINAL_PROTOCOL_SHA
from dormant_kv.benchmark_training import R1_GROUPS,logical_batches


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


@pytest.mark.parametrize('bad_audit_sha',[False,True])
def test_environment_spec_freezes_current_namespace_and_never_releases_test(tmp_path,monkeypatch,bad_audit_sha):
    base=tmp_path/'remote';root=base/'main4';root.mkdir(parents=True);out=tmp_path/'output';out.mkdir()
    source=Path(__file__).resolve().parents[1]
    split=root/'split.json';split.write_bytes((source/'manifests/bfcl_v4_main4_split.json').read_bytes())
    assert digest(split)==MAIN4_SPLIT_SHA
    gate={'passed':True,'thinking':True,'model_revision':'40c069824f4251a91eefaf281ebe4c544efd3e18',
        'admission_amendment':AMENDMENT,'admission_amendment_sha256':AMENDMENT_SHA,
        'protocol_sha256':ORIGINAL_PROTOCOL_SHA,'split_sha256':MAIN4_SPLIT_SHA,'split_manifest':str(split)}
    gatefile=root/'base-selection.json';put(gatefile,gate);gate_sha=digest(gatefile)
    pool={'benchmark':'bfcl','round':1,'pools':{'wake_r1':{'rows':64},'dorm_r1':{'rows':64}},
        'base_selection_sha256':gate_sha,'split_sha256':MAIN4_SPLIT_SHA,'protocol_sha256':ORIGINAL_PROTOCOL_SHA,
        'admission_amendment':AMENDMENT,'admission_amendment_sha256':AMENDMENT_SHA,
        'r1_through_pass':2,'r1_epochs':2,'all_requested_passes_complete':True}
    poolfile=root/'pool.json';put(poolfile,pool);pool_sha=digest(poolfile);runs={}
    for group in R1_GROUPS:
        directory=base/'training'/group;directory.mkdir(parents=True);runs[group]=str(directory)
        checkpoint=directory/'final.safetensors';checkpoint.write_bytes(('synthetic '+group).encode())
        put(directory/'completed.json',{'passed':True,'group':group,'updates':32,'final_checkpoint_only':True,
            'checkpoint_sha256':digest(checkpoint),'pool_manifest_sha256':pool_sha,'base_selection_sha256':gate_sha})
        put(directory/'training.json',{'ema_alpha':0,'skip_tokens':0,'seed':17,'teacher':'frozen_bare','warmup_steps':4,
            'preserve_full_prompts':True,'rope_configuration_changed':False,'min_lr_ratio':.1,'gradient_clip':1.,'epochs':2,
            'learning_rate':.0001 if group.endswith('lora')else .002,
            'loss':'completion_CE_including_EOS'if group.startswith('offline')else'full_vocabulary_forward_KL'})
        batches=list(logical_batches(group,64,epochs=2))
        logs=[{'step':step,'gradient_norm':.1,'loss_by_stream':{'wake_r1':.1},'samples':len(batch)}for step,batch in enumerate(batches,1)]
        draws=[{'step':step,'logical_rank':rank,'stream':stream,'row_index':index,'seed':17+step*8+rank,
            'prompt_sha256':f'{index:064x}'}for step,batch in enumerate(batches,1)for rank,stream,index in batch]
        for name,rows in [('steps',logs),('draws',draws)]:(directory/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n'for r in rows))
    book=root/'book.txt';book.write_text('Synthetic playbook identity only; no benchmark-derived text.')
    bookfile=root/'book-manifest.json';put(bookfile,{'passed':True,'source_pool_manifest_sha256':pool_sha,'generation_calls':1,
        'path':str(book),'kind':'playbook','sha256':digest(book),'rule_count':12,'token_count':500})
    parent=digest(Path(runs['m1'])/'final.safetensors')
    auditfile=root/'r2-audit.json';put(auditfile,{'status':'m2_predefined_skip','all_requested_passes_complete':True,
        'original_training_tasks':160,'source_role':'train_r2','base_selection_sha256':gate_sha,'parent_artifact_sha256':parent,
        'archive':{'full_oss_readback_verified':True},'strict_r2_wake_count':23,'collection_receipt_sha256':'d'*64})
    spec={'base_selection':{'path':str(gatefile),'sha256':gate_sha},'r1_pool_manifest':{'path':str(poolfile),'sha256':pool_sha},
        'train_runs':runs,'playbook_manifest':str(bookfile),
        'r2_collection_audit':{'path':str(auditfile),'sha256':'0'*64 if bad_audit_sha else digest(auditfile)}}
    monkeypatch.setenv('MODERN_BFCL_FINAL_SPEC',json.dumps(spec));monkeypatch.setenv('TRACE_JOB_OUTPUT',str(out))
    def mapped(value):
        return base if str(value)=='/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210'else Path(value)
    with patch.object(finalizer,'Path',side_effect=mapped),patch.object(sys,'argv',['freeze','--code-root',str(source)]):
        if bad_audit_sha:
            with pytest.raises(ValueError,match='R2 audit report changed'):finalizer.main()
            assert not (root/'final-groups.json').exists()
        else:
            finalizer.main();result=json.loads((out/'final-groups-frozen.json').read_text())
            assert result['passed']and result['test_released']is False and len(result['groups'])==8
            assert result['registry']['split_sha256']==MAIN4_SPLIT_SHA
            assert result['registry']['r2_collection_audit_sha256']==digest(auditfile)
            assert digest(Path(result['execution_spec']['path']))==result['execution_spec']['sha256']
    assert not (root/'test-release.json').exists()
    assert not (base/'data/bfcl_v4_mt/base-selection.json').exists()
