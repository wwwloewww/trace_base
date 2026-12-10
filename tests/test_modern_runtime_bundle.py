import hashlib
import io
import subprocess
import tarfile
import pytest
from scripts import modern_control


def test_expanded_dependencies_do_not_reuse_a_legacy_bundle(tmp_path,monkeypatch):
    monkeypatch.setattr(modern_control,'LOCAL',tmp_path)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    legacy=tmp_path/'code'/commit/'modern-runtime.tar';legacy.parent.mkdir(parents=True);legacy.write_bytes(b'legacy controller cache')
    before=hashlib.sha256(legacy.read_bytes()).hexdigest()
    base=['src/dormant_kv/__init__.py'];expanded=base+['src/dormant_kv/planning_text_format.py']
    old,_,_=modern_control.runtime_source_archive(commit,base)
    new,_,fingerprint=modern_control.runtime_source_archive(commit,expanded)
    assert old!=new and len(fingerprint)==64
    with tarfile.open(new)as bundle:assert {m.name for m in bundle if m.isfile()}==set(expanded)
    assert hashlib.sha256(legacy.read_bytes()).hexdigest()==before


def test_incomplete_cached_inventory_is_rejected_before_dispatch(tmp_path,monkeypatch):
    monkeypatch.setattr(modern_control,'LOCAL',tmp_path)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    required=['src/dormant_kv/__init__.py','src/dormant_kv/planning_text_format.py']
    file,_,_=modern_control.runtime_source_archive(commit,required)
    with tarfile.open(file,'w')as bundle:
        data=b'';member=tarfile.TarInfo(required[0]);member.size=0;bundle.addfile(member,io.BytesIO(data))
    with pytest.raises(ValueError,match='Cached runtime source inventory differs'):
        modern_control.runtime_source_archive(commit,required)
