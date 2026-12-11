"""Publish an explicit cross-model code/record allowlist, never private runs."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];EV=ROOT/'evidence/alfworld/cross_model'

def redact(text):
    text=text.replace('/path/to/trace_base','/path/to/trace_base').replace('/home/user','/home/user')
    text=text.replace('oss://PROJECT_BUCKET/trace-base/','oss://PROJECT_BUCKET/trace-base/')
    text=text.replace('PROJECT_BUCKET','PROJECT_BUCKET').replace('PROJECT_USER','PROJECT_USER')
    text=re.sub(r'(?<![\d.])PROJECT_USER_ID(?![\d.])','PROJECT_USER_ID',text)
    text=re.sub(r'https?://[^\s<>\)\]"\']*(?:alibaba-inc\.com|aliyun-inc\.com)[^\s<>\)\]"\']*','https://internal.example/resource',text)
    assert not re.search('OSSAccessKeyId'+'=|Signature'+'=|sk-[A-Za-z0-9]{20,}|BEGIN '+'PRIVATE KEY',text)
    return text

def redact_values(value):
    if isinstance(value,dict):return {k:redact_values(v) for k,v in value.items()}
    if isinstance(value,list):return [redact_values(v) for v in value]
    return redact(value) if isinstance(value,str) else value

def anonymize(value):
    if isinstance(value,dict):
        return {('gpu_uuid_sha256' if k=='gpu_uuid' else k):
            hashlib.sha256(str(v).removeprefix('GPU-').encode()).hexdigest() if k=='gpu_uuid' else
            hashlib.sha256(v.encode()).hexdigest() if k=='task_id' else
            [hashlib.sha256(i.encode()).hexdigest() for i in v] if k.endswith('task_ids') else anonymize(v) for k,v in value.items()}
    if isinstance(value,list):return [anonymize(v) for v in value]
    return value

def names():
    code=sorted({str(p.relative_to(ROOT)) for pattern in ('scripts/*cross_model*.py','scripts/dispatch_cross_preflight.py','tests/test_cross_model*.py') for p in ROOT.glob(pattern)})
    modern=['docs/bfcl_main4_admission_v2.md','reports/bfcl_v4_dev_results.md','docs/bfcl_df_and_tau2_step0.md']+sorted({str(p.relative_to(ROOT)) for pattern in ('scripts/modern_*.py','scripts/run_modern_*.py','tests/test_modern_*.py','tests/test_bfcl_v4_env.py','tests/test_deepplanning_env.py','tests/test_benchmark*.py','src/dormant_kv/benchmark_*.py','src/dormant_kv/bfcl_admission.py') for p in ROOT.glob(pattern)})
    modern += [name for name in ('reports/bfcl_v4_decision_focused_diagnostic.md','reports/tau2_local_sim_step0_probe.md')if (ROOT/name).exists()]
    modern += sorted(str(p.relative_to(ROOT))for p in ROOT.glob('manifests/tau2_local_*.json'))
    return ['README.md','docs/HANDOFF.md','docs/bfcl_admission_decision.md','docs/cross_model_reproduction.md','docs/storage_policy.md','reports/oss_storage_check_2026-12-10.md','reports/alfworld_cross_model_llama31_qwen14b_results.md','reports/h20_multimodal_benchmark_probe.md','scripts/h20_multimodal_probe.py','scripts/prepare_modern_extra_h20.py','scripts/summarize_modern_thinking_probes.py','manifests/bfcl_v4_main4_split.json','manifests/deepplanning_scene_split_v1.json','scripts/finalize_h20_multimodal_probe.py','scripts/cuda_closure_control.py','reports/bfcl_v4_multiturn_results.md','reports/deepplanning_results.md','src/dormant_kv/benchmark_data.py','src/dormant_kv/bfcl_env.py','src/dormant_kv/deepplanning_env.py','src/dormant_kv/planning_text_format.py','tests/test_planning_text_format.py','src/dormant_kv/residual_kv.py','src/dormant_kv/online_distill.py','src/trace_base/kv_prefix.py','src/trace_base/native_bridge.py','src/trace_base/storage.py','src/trace_base/student_context.py','src/trace_base/tau2_local_protocol.py']+code+modern

def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def strip_storage(value):
    if isinstance(value,dict):return {k:strip_storage(v) for k,v in value.items() if k not in ('object_key','archive_object','result_object','producer_result_object','temporary_root','remote_data_root','remote_trajectory_directory','vendor','target') and not k.endswith('_archive_object')}
    if isinstance(value,list):return [strip_storage(v) for v in value]
    return value

def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);p.add_argument('--source-commit',required=True);a=p.parse_args();dst=a.destination.resolve()
    assert dst!=ROOT and (dst/'.git').exists()
    copied=sorted(set(names()))
    for name in copied:
        source=ROOT/name;assert source.is_file() and source.stat().st_size<1024*1024
        target=dst/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(redact(source.read_text()))
    evidence=['protocol.json','model-assets.json','preflight.json','temporary-storage-recovery.json']
    evidence += [name for name in ('A-r1-initial256.json','B-r1-initial256.json','A-r1-max512.json','B-r1-max512.json') if (EV/name).exists()]
    evidence += [name for name in ('A-r1-expansion-protocol.json','A-r1-extension-progress.json','A-r1-training-progress.json','A-r2-initial160.json','A-r2-max256.json','A-r2-expansion-protocol.json','A-r2-extension-progress.json','A-m2-training-progress.json','A-fixed-evaluation-completion.json','B-five-card-handover.json','B-user-closure.json','control-renewal.json','dispatch-latency.json') if (EV/name).exists()]
    evidence += [name for name in ('results.json','A-results.json','B-results.json','A-analysis-archive.json','B-analysis-archive.json','training-summary.json','pool-summary.json') if (EV/name).exists()]
    for name in evidence:
        value=json.loads((EV/name).read_text());value=redact_values(anonymize(strip_storage(value)))
        target=dst/'evidence/alfworld/cross_model'/name;write(target,value);copied.append(str(target.relative_to(dst)))
    for source in sorted((ROOT/'evidence/probe_multimodal').rglob('*.json')):
        name=str(source.relative_to(ROOT));value=redact_values(anonymize(strip_storage(json.loads(source.read_text()))))
        write(dst/name,value);copied.append(name)
    for source in sorted((ROOT/'evidence/storage').glob('*.json')):
        name=str(source.relative_to(ROOT));write(dst/name,redact_values(anonymize(strip_storage(json.loads(source.read_text())))));copied.append(name)
    for folder in ('modern_benchmarks','bfcl_v4_mt','deepplanning','tau2_local_sim'):
        for source in sorted((ROOT/'evidence'/folder).glob('*.json')):
            name=str(source.relative_to(ROOT));write(dst/name,redact_values(anonymize(strip_storage(json.loads(source.read_text())))));copied.append(name)
    run=ROOT/'runs/alfworld/cross_model';progress={}
    for name in ('initial-status.json','pipeline-status.json','archived-training-progress.json','compute-policy.json','A-r1-extension-status.json','A-r2-extension-status.json','B-dynamic-collection.json','B-user-closure-progress.json'):
        if (run/name).exists():progress[name]=json.loads((run/name).read_text())
    progress['publication_status']='IN_PROGRESS' if not (EV/'results.json').exists() else 'fixed_results_available'
    if (EV/'B-user-closure.json').exists():
        progress['publication_status']='A_SEALED_B_CLOSED_STORAGE_CLEANED_NEW_TRACKS_STEP0_AUTHORIZED'
    if (ROOT/'evidence/bfcl_v4_mt/step1-status.json').exists():
        progress['publication_status']='HISTORICAL_TRACKS_SEALED_BFCL_STEP1_RUNNING_DP_SCENE_APPROVAL_PENDING'
        step1=json.loads((ROOT/'evidence/bfcl_v4_mt/step1-status.json').read_text())
        if step1.get('BFCL_train_r1',{}).get('status')=='three_authorized_passes_complete_target_unmet':
            progress['publication_status']='BFCL_R1_ADMISSION_UNMET_DP_SCENE_APPROVAL_PENDING'
    if (ROOT/'evidence/modern_benchmarks/thinking-probe-authorization.json').exists():
        progress['publication_status']='APPROVED_BFCL_THINKING_AND_DP_FOUR_MODE_PROBES_IN_PROGRESS'
    if (ROOT/'evidence/modern_benchmarks/thinking-probes-progress.json').exists():
        probe=json.loads((ROOT/'evidence/modern_benchmarks/thinking-probes-progress.json').read_text())
        if probe.get('status')=='completed_report_required':progress['publication_status']='APPROVED_PROBES_COMPLETE_REPORT_REQUIRED_NO_NEW_R1'
    if (ROOT/'evidence/bfcl_v4_mt/thinking-r1-progress.json').exists():
        r1=json.loads((ROOT/'evidence/bfcl_v4_mt/thinking-r1-progress.json').read_text())
        progress['publication_status']='BFCL_14B_THINKING_R1_'+('COLLECTION_RUNNING' if r1['status']=='running' else 'FROZEN_REPORT_REQUIRED' if r1['status']=='frozen' else 'TARGET_UNMET_REPORT_REQUIRED')
    # The original coordinator still reports its immutable 160-row gate.
    # The separately approved main-four amendment takes precedence over it.
    if (ROOT/'evidence/bfcl_v4_mt/main4-admission-amendment-v2.json').exists():
        progress['publication_status']='BFCL_MAIN4_ADMISSION_V2_AUDIT_PENDING'
        amended=ROOT/'evidence/bfcl_v4_mt/thinking-r1-amended-pool-status.json'
        if amended.exists():
            current=json.loads(amended.read_text())
            progress['publication_status']='BFCL_MAIN4_ADMISSION_V2_'+current['status'].upper()
            if current['status']=='frozen' and (ROOT/'evidence/bfcl_v4_mt/thinking-r1-training-launch.json').exists():
                progress['publication_status']='BFCL_MAIN4_R1_FROZEN_SIX_TRAINING_STARTED'
    if (ROOT/'evidence/bfcl_v4_mt/thinking-r1-training-final.json').exists():
        progress['publication_status']='BFCL_MAIN4_R1_TRAINING_COMPLETE'
        live=ROOT/'evidence/bfcl_v4_mt/thinking-r2-live.json'
        if live.exists():
            current=json.loads(live.read_text())
            progress['publication_status']='BFCL_MAIN4_R1_COMPLETE_R2_'+current['status'].upper()
    r2_execution=ROOT/'evidence/bfcl_v4_mt/thinking-r2-execution.json'
    if r2_execution.exists():
        progress['publication_status']='BFCL_MAIN4_'+json.loads(r2_execution.read_text())['status'].upper()
    dev_progress=ROOT/'evidence/bfcl_v4_mt/thinking-dev-progress.json'
    if dev_progress.exists():
        progress['publication_status']='BFCL_MAIN4_'+json.loads(dev_progress.read_text())['status'].upper()
    if (ROOT/'evidence/modern_benchmarks/dev-completion.json').exists():
        progress['publication_status']='BFCL_MAIN4_DEV_COMPLETE_AWAITING_USER_DECISION_DP_CLOSED'
    if (ROOT/'evidence/modern_benchmarks/ab-tracks-progress.json').exists():
        progress['publication_status']='BFCL_DF_AND_TAU2_'+json.loads((ROOT/'evidence/modern_benchmarks/ab-tracks-progress.json').read_text())['status'].upper()
    progress['completed_independent_model_analyses']=[model for model in 'AB' if (EV/(model+'-results.json')).exists()]
    progress['raw_trajectories_or_training_pools_released']=False;progress['signed_capabilities_released']=False
    target=dst/'evidence/alfworld/cross_model/execution-progress.json';write(target,redact_values(progress));copied.append(str(target.relative_to(dst)))
    record={'gitlab_code_commit':a.source_commit,'scientific_base_commit':'6000047624e87b607bf351655671505ae180ccf6','github_repository':'https://github.com/wwwloewww/trace_base',
        'status':progress['publication_status'],'files':sorted(copied),'weights_raw_data_credentials_or_signed_links_released':False,
        'publication_fingerprints':{name:hashlib.sha256((dst/name).read_bytes()).hexdigest() for name in copied}}
    write(dst/'docs/cross_model_source.json',record)
    print(json.dumps({'copied_files':len(copied)+1,'status':record['status'],'source_commit':a.source_commit}))

if __name__=='__main__':main()
