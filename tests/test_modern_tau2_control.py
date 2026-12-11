import hashlib,io,json,sys,tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import cross_model_control as control


def test_private_logs_verified_but_not_written_locally(tmp_path):
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz')as archive:
        for name,data in [('worker.log',b'private train user conversation'),('output/tau2-local-complete.json',b'{"passed": true, "phase": "determinism"}')]:
            m=tarfile.TarInfo(name);m.size=len(data);archive.addfile(m,io.BytesIO(data))
    raw=buffer.getvalue();file=tmp_path/'plan.json';plan={'archive_object':'oss://project/control.tar.gz','result_object':'oss://project/result.json'}
    result={'archive_size':len(raw),'archive_sha256':hashlib.sha256(raw).hexdigest(),'exit_code':0}
    with patch.object(control,'oss_json',return_value=result),patch.object(control.subprocess,'run',return_value=SimpleNamespace(stdout=raw)):
        receipt=control._collect_tau2_counts(file,plan)
    assert receipt['full_oss_readback_verified']
    assert not receipt['raw_worker_logs_written_locally']
    assert json.loads((tmp_path/'retrieved/output/tau2-local-complete.json').read_text())['passed']
    assert not list(tmp_path.rglob('*.tar.gz'))and not list(tmp_path.rglob('worker.log'))


def test_control_archive_bad_sha_rejected(tmp_path):
    with patch.object(control,'oss_json',return_value={'archive_size':3,'archive_sha256':'bad'}),patch.object(control.subprocess,'run',return_value=SimpleNamespace(stdout=b'xxx')):
        with pytest.raises(ValueError):control._collect_tau2_counts(tmp_path/'plan.json',{'archive_object':'oss://project/control','result_object':'oss://project/result'})


def test_invalid_id_rejected_before_any_publication(tmp_path):
    with patch.object(control,'RUN',tmp_path),patch.object(control,'bucket')as bucket:
        with pytest.raises(ValueError,match='command id'):control.publish(2,'cross-modern-UPPER',{},['python'])
    bucket.assert_not_called()
    assert not list(tmp_path.iterdir())
