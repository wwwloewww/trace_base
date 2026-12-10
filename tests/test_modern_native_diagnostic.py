import json
from pathlib import Path
import pytest
from scripts import run_modern_planning_native_diagnostic as queue


def setup_attempt(tmp_path,monkeypatch,name='slot01-diagnostic-v1'):
    local=tmp_path/'local';run=tmp_path/'run';local.mkdir();(run/'private').mkdir(parents=True)
    plan=run/'jobs'/name/'plan.json';plan.parent.mkdir(parents=True);plan.write_text('{}')
    (plan.parent/'retrieved').mkdir()
    (plan.parent/'retrieved/worker.log').write_text("ModuleNotFoundError: No module named 'dormant_kv.planning_text_format'")
    (run/'private'/(name+'.json')).write_text(json.dumps({'env':{'MODERN_PLANNING_NATIVE_REGRADE':'{}'}}))
    (local/'dp-native-format-regrade14b4096-job.json').write_text(json.dumps({'plan':str(plan)}))
    monkeypatch.setattr(queue,'LOCAL',local);monkeypatch.setattr(queue,'RUN',run)
    return plan


def test_busy_workers_are_not_interrupted_for_diagnostic(tmp_path,monkeypatch):
    setup_attempt(tmp_path,monkeypatch)
    monkeypatch.setattr(queue,'collect',lambda p:{'exit_code':1,'full_oss_readback_verified':True})
    monkeypatch.setattr(queue,'mailboxes',lambda:{'slot01':{'status_object':'status'}})
    monkeypatch.setattr(queue,'oss_json',lambda p:{'stage':'running'})
    monkeypatch.setattr(queue,'slot_ready',lambda *args:False)
    monkeypatch.setattr(queue,'dispatch',lambda *args,**kwargs:pytest.fail('busy worker was used'))
    assert queue.tick()['status']=='waiting_for_prepared_idle_slot'


def test_pending_recovery_never_publishes_a_duplicate(tmp_path,monkeypatch):
    setup_attempt(tmp_path,monkeypatch,'slot03-diagnostic-v2')
    monkeypatch.setattr(queue,'collect',lambda p:None)
    monkeypatch.setattr(queue,'dispatch',lambda *args,**kwargs:pytest.fail('duplicate recovery'))
    assert queue.tick()['status']=='native_format_diagnostic_running'


def test_second_attempt_failure_requires_inspection(tmp_path,monkeypatch):
    setup_attempt(tmp_path,monkeypatch,'slot03-diagnostic-v2')
    monkeypatch.setattr(queue,'collect',lambda p:{'exit_code':1,'full_oss_readback_verified':True})
    with pytest.raises(RuntimeError,match='Unexpected diagnostic failure'):queue.tick()
