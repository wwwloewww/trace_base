import copy
import json
from pathlib import Path
import pytest
from dormant_kv.bfcl_admission import (AMENDMENT,AMENDMENT_SHA,MAIN4_SPLIT_SHA,
    ORIGINAL_PROTOCOL_SHA,r1_epochs,pool_schedule,validate_base_binding)
from dormant_kv.benchmark_training import R1_GROUPS,logical_batches,validate_pools
from dormant_kv.benchmark_pools import prompt_hash
from dormant_kv.benchmark_final import KINDS,validate_registry
from dormant_kv.benchmark_data import SealedTaskStore


def manifest(n=79,through_pass=2):
    return {'benchmark':'bfcl','round':1,'admission_amendment':copy.deepcopy(AMENDMENT),
        'admission_amendment_sha256':AMENDMENT_SHA,'split_sha256':MAIN4_SPLIT_SHA,
        'protocol_sha256':ORIGINAL_PROTOCOL_SHA,'all_requested_passes_complete':True,
        'pools':{'wake_r1':{'rows':n}},'r1_through_pass':through_pass,
        'r1_epochs':2 if n<120 else 1}


@pytest.mark.parametrize('count,through,expected',[(64,2,2),(79,2,2),(119,2,2),(120,0,1),(120,2,1),(240,1,1)])
def test_count_dependent_epochs(count,through,expected):
    assert r1_epochs(count,through,AMENDMENT)==expected


@pytest.mark.parametrize('count,through',[(63,2),(64,0),(119,1),(241,2),(120,3)])
def test_no_early_low_pool_or_outside_limit(count,through):
    with pytest.raises(PermissionError):r1_epochs(count,through,AMENDMENT)


@pytest.mark.parametrize('n,epochs',[(64,2),(79,2),(119,2),(120,1)])
def test_six_groups_match_all_wake_rows_ranks_and_generation_seeds(n,epochs):
    reference=None
    for group in R1_GROUPS:
        batches=list(logical_batches(group,n,epochs=epochs))
        wake=[(step,rank,index,17+step*8+rank) for step,batch in enumerate(batches,1)
              for rank,label,index in batch if label=='wake_r1']
        if reference is None:reference=wake
        assert wake==reference
        assert len(batches)==epochs*((n+3)//4)
        assert sorted(r[2] for r in wake)==sorted(list(range(n))*epochs)
        dorm=[index for batch in batches for _,label,index in batch if label=='dorm_r1']
        assert sorted(dorm)==([] if group.startswith('unanchored') else sorted(list(range(n))*epochs))


@pytest.mark.parametrize('n2',[24,25,48])
def test_m2_exact_two_wake_epochs_and_fixed_2_2_4(n2):
    batches=list(logical_batches('m2',79,n2,epochs=2))
    assert len(batches)==n2
    assert all([label for _,label,_ in b]==['wake_r2']*2+['wake_r1']*2+['dorm_r1']*2+['dorm_r2']*2 for b in batches)
    assert sorted(i for b in batches for _,label,i in b if label=='wake_r2')==sorted(list(range(n2))*2)


def test_manifest_binds_protocol_split_and_actual_epochs():
    good=manifest();assert pool_schedule(good,benchmark='bfcl')[1:]==(2,2)
    for key,value in [('split_sha256','0'*64),('protocol_sha256','0'*64),
                      ('admission_amendment_sha256','0'*64),('r1_epochs',1),('all_requested_passes_complete',False)]:
        bad=copy.deepcopy(good);bad[key]=value
        with pytest.raises(PermissionError):pool_schedule(bad,benchmark='bfcl')
    with pytest.raises(PermissionError):pool_schedule(good,benchmark='deepplanning')
    gate={'admission_amendment':AMENDMENT,'split_sha256':MAIN4_SPLIT_SHA,'protocol_sha256':ORIGINAL_PROTOCOL_SHA,
          'admission_amendment_sha256':AMENDMENT_SHA,'thinking':True,'model_revision':'40c069824f4251a91eefaf281ebe4c544efd3e18'}
    validate_base_binding(gate,good)
    gate['thinking']=False
    with pytest.raises(PermissionError):validate_base_binding(gate,good)


def pool(count,stream):
    result=[]
    for i in range(count):
        ids=[i,1 if stream.startswith('wake') else 2];dorm=stream.startswith('dorm')
        result.append({'task_id':('r2-' if stream.endswith('r2') else 'r1-')+str(i),
            'source_split':'train_r2' if stream.endswith('r2') else 'train_r1','student_input_ids':ids,
            'teacher_input_ids':ids if dorm else ids+[3],'student_prompt':'s','teacher_prompt':'s' if dorm else 't',
            'prompt_sha256':prompt_hash(ids),'strict_branch_success':True,'root_success':False,'completion_ids':[2]})
    return result


def test_actual_pool_admission_and_legacy_thresholds_remain_separate():
    pools={s:pool(64,s) for s in ('wake_r1','dorm_r1')}
    validate_pools(pools,benchmark='bfcl',round_id=1,amendment=AMENDMENT,r1_through_pass=2)
    with pytest.raises(ValueError):validate_pools(pools,benchmark='bfcl',round_id=1)
    pools.update({s:pool(24,s) for s in ('wake_r2','dorm_r2')})
    validate_pools(pools,benchmark='bfcl',round_id=2,amendment=AMENDMENT,r1_through_pass=2)
    pools['wake_r2'].pop();pools['dorm_r2'].pop()
    with pytest.raises(ValueError):validate_pools(pools,benchmark='bfcl',round_id=2,amendment=AMENDMENT,r1_through_pass=2)


def test_final_registry_skip_threshold_is_24_only_for_bound_main_four():
    groups={name:{'kind':kind,'sha256':('1' if kind=='bare' else '2')*64,'final_checkpoint_only':True,
                  'rule_count':12,'token_count':500} for name,kind in KINDS.items() if name!='Dormant KV M2'}
    record={'groups':groups,'all_final_checkpoints_frozen':True,'base_selection_sha256':'1'*64,
            'split_sha256':MAIN4_SPLIT_SHA,'admission_amendment':AMENDMENT,
            'm2_skip':{'strict_r2_wake_count':23,'collection_receipt_sha256':'4'*64}}
    validate_registry(record,benchmark='bfcl',base_sha='1'*64,split_sha=MAIN4_SPLIT_SHA)
    record['m2_skip']['strict_r2_wake_count']=24
    with pytest.raises(PermissionError):validate_registry(record,benchmark='bfcl',base_sha='1'*64,split_sha=MAIN4_SPLIT_SHA)


def test_sealed_store_applies_same_skip_gate_before_opening_any_test_body(tmp_path):
    split=Path(__file__).resolve().parents[1]/'manifests/bfcl_v4_main4_split.json'
    store=SealedTaskStore(tmp_path,split)
    release={'split_sha256':MAIN4_SPLIT_SHA,'all_final_checkpoints_frozen':True,'dev_engineering_checks_passed':True,
        'final_groups':{name:'1'*64 for name in KINDS if name!='Dormant KV M2'},'admission_amendment':AMENDMENT,
        'm2_skip':{'strict_r2_wake_count':24,'collection_receipt_sha256':'4'*64}}
    file=tmp_path/'release.json';file.write_text(json.dumps(release))
    with pytest.raises(PermissionError,match='skip'):store.load('test',release=file)
    assert not (tmp_path/'test.jsonl').exists()


def test_completed_third_scan_freezes_a_separate_64_row_pool_without_model_calls(tmp_path,monkeypatch):
    import argparse
    import sys
    scripts=Path(__file__).resolve().parents[1]/'scripts';monkeypatch.syspath_prepend(str(scripts))
    import modern_bfcl_thinking_r1 as audit_module
    import modern_collect_bfcl as archives
    scope=tmp_path/'scope';output=tmp_path/'control';output.mkdir();scope.mkdir()
    monkeypatch.setenv('TRACE_JOB_OUTPUT',str(output))
    monkeypatch.setenv('MODERN_BFCL_ADMISSION_AMENDMENT',json.dumps(AMENDMENT))
    monkeypatch.setenv('MODERN_POOL_ARCHIVE','{}')
    monkeypatch.setattr(archives,'archive_chunk',lambda *args,**kwargs:{'full_oss_readback_verified':True})
    cohort=[{'id':f'task-{i}'} for i in range(320)]
    for name in ('protocol.json','main4-split.json','probe-admission.json'):(scope/name).write_text('{}')
    before=(scope/'protocol.json').read_bytes()
    wakes=pool(64,'wake_r1');dorms=pool(64,'dorm_r1')
    for i,row in enumerate(cohort):
        identifier=row['id'];flip=i<64
        record={'task_id':identifier,'source_split':'train_r1','protocol_sha256':ORIGINAL_PROTOCOL_SHA,
            'model_revision':audit_module.REVISION,'reflection_pass':0,'root_success':not flip,'strict_flip':flip}
        file=scope/'status/pass0'/(identifier+'.json');file.parent.mkdir(parents=True,exist_ok=True);file.write_text(json.dumps(record))
        if flip:
            wakes[i]['task_id']=identifier;dorms[i]['task_id']=identifier
            wakes[i]['action_class']='tool';dorms[i]['action_class']='tool' if i%2 else 'clarification_or_final'
            file=scope/'pass0'/f'shard{i%8:02d}-of-08'/identifier/'pool-candidates.json'
            file.parent.mkdir(parents=True);file.write_text(json.dumps({'wake':[wakes[i]],'dorm':[dorms[i]]}))
    config={'definition':{'split':{'roles':{'train_r1':cohort}}},'protocol':{'main4_split_sha256':MAIN4_SPLIT_SHA}}
    audit_module.audit(argparse.Namespace(reflection_pass=2),config,scope,ORIGINAL_PROTOCOL_SHA)
    result=json.loads((output/'thinking-r1-audit.json').read_text())
    assert result['status']=='frozen' and result['r1_epochs']==2
    assert result['pools']['wake_r1']['rows']==result['pools']['dorm_r1']['rows']==64
    assert result['automatic_training_started'] is False
    frozen=json.loads((scope/'frozen-pools-v2/pool-manifest.json').read_text())
    assert pool_schedule(frozen,benchmark='bfcl')[1:]==(2,2)
    assert not (scope/'frozen-pools').exists()
    assert (scope/'protocol.json').read_bytes()==before


def test_main_four_projection_preserves_role_and_order_without_opening_test(tmp_path):
    root=Path(__file__).resolve().parents[1]
    source=root/'manifests/bfcl_v4_mt_split.json';target=root/'manifests/bfcl_v4_main4_split.json'
    manifest_source=json.loads(source.read_text());manifest_target=json.loads(target.read_text())
    # Identity-only synthetic rows exercise projection; no benchmark question or answer is read.
    (tmp_path/'train_r2.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in manifest_source['roles']['train_r2']))
    store=SealedTaskStore(tmp_path,target,source_manifest=source)
    rows=store.load('train_r2')
    assert rows==manifest_target['roles']['train_r2'] and len(rows)==160
    with pytest.raises(PermissionError):store.load('test')
    assert not (tmp_path/'test.jsonl').exists()


def test_training_coordinator_uses_only_the_new_verified_pool_namespace(tmp_path,monkeypatch):
    scripts=Path(__file__).resolve().parents[1]/'scripts';monkeypatch.syspath_prepend(str(scripts))
    import run_modern_bfcl_training as scheduler
    audit={'status':'frozen','all_requested_passes_complete':True,'source_role':'train_r1',
        'archive':{'full_oss_readback_verified':True},'pool_manifest_sha256':'a'*64,'through_pass':2,
        'admission_amendment':AMENDMENT,'pools':{'wake_r1':{'rows':64,'path':'/project/frozen-pools-v2/wake_r1.jsonl'},
                                               'dorm_r1':{'rows':64}}}
    file=tmp_path/'bfcl-main4-admission-v2-status.json';file.write_text(json.dumps({'status':'frozen','pool_audit':audit}))
    monkeypatch.setattr(scheduler,'LOCAL',tmp_path);monkeypatch.setattr(scheduler,'idle_slots',lambda:[8])
    calls=[]
    def submit(*args,**kwargs):calls.append((args,kwargs));return Path('new-plan')
    monkeypatch.setattr(scheduler,'dispatch',submit)
    result=scheduler.advance(thinking_main4=True)
    assert result['status']=='preparing_admitted_R1_training'
    assert calls[0][0][0]==8 and calls[0][0][2]=='modern_prepare_bfcl_training.py'
    assert '/project/frozen-pools-v2/pool-manifest.json' in calls[0][0][3]
    assert (tmp_path/'bfcl-main4-training-prepare-job.json').exists()
    assert not (tmp_path/'bfcl-training-prepare-job.json').exists()
