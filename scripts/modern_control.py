"""Dispatch immutable committed modern-benchmark code to the retained H20s only."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import asset,publish,bucket,mailboxes

LOCAL=ROOT/'runs/modern_benchmarks'
REMOTE='/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210'


def capability(key):
    b=bucket()
    return {'object':key,'put':b.sign_url('PUT',key,604800,headers={'Content-Type':'application/octet-stream'}),
            'get':b.sign_url('GET',key,604800)}


def runtime_source_archive(commit,required):
    source=LOCAL/'code'/commit;source.mkdir(parents=True,exist_ok=True)
    inventory=hashlib.sha256('\n'.join(required).encode()).hexdigest()
    bundle=source/f'modern-runtime-{inventory[:16]}.tar'
    if not bundle.exists():
        pending=bundle.with_name(bundle.name+f'.{os.getpid()}.staging')
        subprocess.run(['git','-C',str(ROOT),'archive','--format=tar','--output',str(pending),commit,*required],check=True)
        with tarfile.open(pending)as archive:
            if {m.name for m in archive if m.isfile()}!=set(required):raise ValueError('Runtime source inventory is incomplete')
        pending.replace(bundle)
    with tarfile.open(bundle)as archive:
        if {m.name for m in archive if m.isfile()}!=set(required):raise ValueError('Cached runtime source inventory differs')
    return bundle,f'src-{commit}-{inventory[:16]}.tar',inventory


def dispatch(slot,identity,script,arguments=(),*,extra_env=None,spec=None,timeout=21600):
    if slot not in range(1,10) or f'slot{slot:02d}' not in mailboxes():raise ValueError('Only registered retained H20 mailboxes may execute experiments')
    commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    source=LOCAL/'code'/commit;source.mkdir(parents=True,exist_ok=True)
    required=['src/trace_base/__init__.py','src/trace_base/kv_prefix.py','src/trace_base/lora.py',
        'src/dormant_kv/__init__.py','src/dormant_kv/residual_kv.py','src/dormant_kv/generation.py',
        'src/dormant_kv/online_distill.py','src/dormant_kv/benchmark_data.py','src/dormant_kv/benchmark_policy.py',
        'src/dormant_kv/benchmark_pools.py','src/dormant_kv/benchmark_training.py','src/dormant_kv/bfcl_admission.py',
        'src/dormant_kv/benchmark_planning_data.py',
        'src/dormant_kv/benchmark_final.py',
        'src/dormant_kv/benchmark_decision_focused.py',
        'src/dormant_kv/benchmark_file_group.py',
        'src/dormant_kv/benchmark_playbook.py',
        'src/dormant_kv/bfcl_env.py','src/dormant_kv/deepplanning_env.py',
        'src/dormant_kv/planning_text_format.py']
    bundle,asset_name,inventory=runtime_source_archive(commit,required)
    assets={'cross/modern/'+asset_name:asset(bundle)}
    support={'modern_collect_bfcl.py'}
    if script in ('modern_tau2_calibrate_contract.py','modern_tau2_calibrate_review.py','modern_tau2_calibrate_audit.py'):support.add('modern_tau2_user_contract.py')
    if script=='modern_tau2_bootstrap.py':support.update({'modern_tau2_model_worker.py','modern_tau2_cpu_driver.py','modern_tau2_user_contract.py'})
    if script=='modern_bfcl_thinking_r1.py':support.add('modern_bfcl_thinking_probe.py')
    if script in ('modern_recover_m1.py','modern_train_bfcl_df.py','modern_train_bfcl_df_world4.py'):support.add('modern_train_benchmark.py')
    for name in {script,*support}:
        contents=subprocess.check_output(['git','-C',str(ROOT),'show',commit+':scripts/'+name])
        file=source/name
        if file.exists() and file.read_bytes()!=contents:raise ValueError('Committed source snapshot changed')
        if not file.exists():file.write_bytes(contents)
        assets['cross/modern/'+name]=asset(file)
    code=REMOTE+'/code/'+commit+f'/slot{slot:02d}'
    bootstrap=("import os,sys,tarfile,runpy\nfrom pathlib import Path\n"
        "for key in ['TMPDIR','HF_HOME','UV_CACHE_DIR','PIP_CACHE_DIR','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR','TRITON_CACHE_DIR']: Path(os.environ[key]).mkdir(parents=True,exist_ok=True)\n"
        +f"root=Path({code!r});root.mkdir(parents=True,exist_ok=True)\n"
        +f"with tarfile.open('/workspace/trace-base-closure-cuda/cross/modern/{asset_name}') as archive:\n"
        +" for member in archive:\n"
        +"  name=Path(member.name)\n"
        +"  assert not name.is_absolute() and '..' not in name.parts and name.parts[0]=='src'\n"
        +"  if member.isdir(): continue\n"
        +"  assert member.isfile()\n"
        +"  dest=root/name;data=archive.extractfile(member).read();dest.parent.mkdir(parents=True,exist_ok=True)\n"
        +"  if dest.exists():\n"
        +"   assert dest.read_bytes()==data\n"
        +"  else:\n"
        +"   pending=dest.with_name(dest.name+'.'+os.environ.get('HOSTNAME','worker')+'.'+str(os.getpid())+'.staging');pending.write_bytes(data)\n"
        +"   try: pending.replace(dest)\n"
        +"   except OSError:\n"
        +"    if not dest.exists() or dest.read_bytes()!=data: raise\n"
        +"    pending.unlink(missing_ok=True)\n"
        +f"sys.argv={[script,'--code-root',code,*arguments]!r}\n"
        +f"runpy.run_path('/workspace/trace-base-closure-cuda/cross/modern/{script}',run_name='__main__')")
    env={'TMPDIR':REMOTE+f'/tmp/slot{slot:02d}','HF_HOME':REMOTE+'/cache/hf','UV_CACHE_DIR':REMOTE+'/cache/uv',
        'PIP_CACHE_DIR':REMOTE+'/cache/pip','CUDA_CACHE_PATH':REMOTE+'/cache/cuda','TORCH_EXTENSIONS_DIR':REMOTE+'/cache/torch-extensions',
        'TRITON_CACHE_DIR':REMOTE+'/cache/triton','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1',
        **(extra_env or {})}
    folder=publish(slot,identity,assets,['/workspace/trace-base-closure-cuda/.venv/bin/python','-c',bootstrap],
        env=env,timeout=timeout,spec={'phase':'modern benchmark execution','code_commit':commit,'source_inventory_sha256':inventory,**(spec or {})})
    return folder/'plan.json'
