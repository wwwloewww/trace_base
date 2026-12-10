import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch
import pytest
from scripts import modern_prepare_bfcl_training as preparation
from dormant_kv.bfcl_admission import AMENDMENT,AMENDMENT_SHA,MAIN4_SPLIT_SHA,ORIGINAL_PROTOCOL_SHA
from dormant_kv.benchmark_pools import prompt_hash


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('wrong_parent',[False,True])
def test_M2_preparation_binds_all_streams_fixed_parent_and_two_epochs(tmp_path,monkeypatch,wrong_parent):
    base=tmp_path/'remote';base.mkdir();out=tmp_path/'out';out.mkdir()
    gate={'passed':True,'thinking':True,'model_revision':'40c069824f4251a91eefaf281ebe4c544efd3e18',
        'admission_amendment':AMENDMENT,'admission_amendment_sha256':AMENDMENT_SHA,
        'split_sha256':MAIN4_SPLIT_SHA,'protocol_sha256':ORIGINAL_PROTOCOL_SHA}
    gatefile=base/'gate.json';gatefile.write_text(json.dumps(gate));gate_sha=digest(gatefile)
    checkpoint=base/'final.safetensors';checkpoint.write_bytes(b'synthetic checkpoint identity only')
    parent={'passed':True,'group':'m1','final_checkpoint_only':True,'base_selection_sha256':gate_sha,
        'checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint),'pool_manifest_sha256':'b'*64}
    parentfile=base/'parent.json';parentfile.write_text(json.dumps(parent))
    pools={}
    for stream,count in [('wake_r1',64),('dorm_r1',64),('wake_r2',24),('dorm_r2',24)]:
        rows=[]
        for i in range(count):
            dorm=stream.startswith('dorm');ids=[i,2 if dorm else 1]
            rows.append({'task_id':stream[-2:]+str(i),'source_split':'train_'+stream[-2:],
                'prompt_sha256':prompt_hash(ids),'student_input_ids':ids,'teacher_input_ids':ids if dorm else ids+[3],
                'student_prompt':'s','teacher_prompt':'s'if dorm else't','completion_ids':[2],
                'strict_branch_success':True,'root_success':False})
        file=base/(stream+'.jsonl');file.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        pools[stream]={'path':str(file),'sha256':digest(file),'rows':count}
    manifest={'benchmark':'bfcl','round':2,'pools':pools,'all_requested_passes_complete':True,
        'base_selection':{'path':str(gatefile),'sha256':gate_sha},'base_selection_sha256':gate_sha,
        'admission_amendment':AMENDMENT,'admission_amendment_sha256':AMENDMENT_SHA,
        'protocol_sha256':ORIGINAL_PROTOCOL_SHA,'split_sha256':MAIN4_SPLIT_SHA,
        'r1_through_pass':2,'r1_epochs':2,'r2_epochs':2,'r1_pool_manifest_sha256':'b'*64,
        'parent_artifact_sha256':'0'*64 if wrong_parent else digest(checkpoint)}
    poolfile=base/'pool-manifest.json';poolfile.write_text(json.dumps(manifest))
    source=Path(__file__).resolve().parents[1]
    def mapped(value):
        return base if str(value)=='/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210' else Path(value)
    monkeypatch.setenv('TRACE_JOB_OUTPUT',str(out))
    with patch.object(preparation,'Path',side_effect=mapped),patch.object(sys,'argv',[
        'prepare','--code-root',str(source),'--pool-manifest',str(poolfile),'--pool-sha256',digest(poolfile),
        '--parent-manifest',str(parentfile)]):
        if wrong_parent:
            with pytest.raises(PermissionError,match='parent differs'):preparation.main()
            assert not (out/'training-plan-prepared.json').exists()
        else:
            preparation.main();report=json.loads((out/'training-plan-prepared.json').read_text())
            assert set(report['jobs'])=={'m2'} and report['jobs']['m2']['expected_updates']==24
            spec=json.loads(Path(report['jobs']['m2']['spec']).read_text())
            assert spec['parent']=={'path':str(checkpoint),'sha256':digest(checkpoint)}
            assert report['r2_epochs']==2 and report['models_loaded']==0
