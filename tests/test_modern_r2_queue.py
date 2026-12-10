import json
import pytest
from scripts import run_modern_bfcl_thinking_r2 as queue


def test_R2_does_not_submit_before_archived_final_M1(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'LOCAL',tmp_path)
    monkeypatch.setattr(queue,'dispatch',lambda *args,**kwargs:pytest.fail('premature R2 submission'))
    assert queue.tick()['status']=='waiting_for_final_M1'


def test_failed_M1_cannot_be_a_round_two_parent(tmp_path,monkeypatch):
    plan=tmp_path/'plan.json';plan.write_text('{}')
    (tmp_path/'bfcl-main4-training-m1-job.json').write_text(json.dumps({'plan':str(plan)}))
    monkeypatch.setattr(queue,'LOCAL',tmp_path)
    monkeypatch.setattr(queue,'collect',lambda p:{'exit_code':1,'full_oss_readback_verified':True})
    monkeypatch.setattr(queue,'dispatch',lambda *args,**kwargs:pytest.fail('failed parent submitted'))
    with pytest.raises(RuntimeError,match='R2 stage failed'):queue.tick()
