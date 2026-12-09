"""Summarize actual bounded probe evidence without launching further experiments."""
import hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset
EV=ROOT/'evidence/probe_multimodal'

def read(p):return json.loads(p.read_text())
def main():
    folder=RUN/'jobs/slot01-cross-h20-multimodal-probe-v1';receipt=read(folder/'retrieval.json');assert receipt['full_oss_readback_verified'] and receipt['exit_code']==0
    raw=read(folder/'retrieved/output/h20-probe.json');closure=read(ROOT/'evidence/alfworld/cross_model/B-user-closure.json')
    assert closure['remaining_B_actor_or_client_processes']==0 and closure['H20_holders_retained']==5
    meta=read(ROOT/'runs/probe_multimodal/model-metadata.json');packages=read(ROOT/'runs/probe_multimodal/package-metadata.json')
    requirements=read(ROOT/'runs/probe_multimodal/benchmark-requirements.json')
    EV.mkdir(parents=True,exist_ok=True);models=[]
    for row in meta['models']:
        name=row['repo_id'].split('/')[-1];cfgpath=ROOT/'runs/probe_multimodal'/(name+'-config.json');cfg=read(cfgpath);text=cfg.get('text_config',cfg)
        target=EV/'models'/(name+'-config.json');target.parent.mkdir(exist_ok=True);shutil.copyfile(cfgpath,target)
        tokenizer=ROOT/'runs/probe_multimodal'/(name+'-tokenizer_config.json');assert tokenizer.stat().st_size>0
        models.append({'repo_id':row['repo_id'],'revision':row['revision'],'license':row['license'],'gated':row.get('gated'),
            'config_url':'https://huggingface.co/'+row['repo_id']+'/raw/'+row['revision']+'/config.json',
            'architecture':cfg['architectures'][0],'model_type':cfg['model_type'],'text_model_type':text.get('model_type'),
            'num_hidden_layers':text['num_hidden_layers'],'num_key_value_heads':text['num_key_value_heads'],
            'head_dim':text.get('head_dim',text['hidden_size']//text['num_attention_heads']),
            'head_dim_derived_if_missing':'head_dim' not in text,'full_attention_language_backbone':not text.get('use_sliding_window',False) and not text.get('layer_types'),
            'config_sha256':hashlib.sha256(cfgpath.read_bytes()).hexdigest(),'tokenizer_config_sha256':hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
            'status':'architecture_feasible_weights_not_loaded','HF_metadata_and_small_config_access':True,
            'mirror_attempts':row.get('sources',[]),'pretrained_weights_downloaded':False})
    decisions={
      'AndroidWorld':('受阻（当前容器）','缺/dev/kvm、Android Emulator/ADB；当前Python3.10，官方要求3.11+。可考虑另配模拟器执行端，尚未验证。'),
      'OSWorld-Verified':('受阻（当前容器）','缺KVM设备、QEMU/容器运行时及桌面镜像；外置桌面执行端未配置。CPU有vmx/svm不代表KVM设备可用。'),
      'VisualWebArena':('受阻（当前未部署）','缺Playwright/Chromium，无头截图未生成；缺独立网站后端与资产。后端可外置，不要求模型容器自身运行VM。'),
      'BALROG':('可行（需分环境补依赖）','不内在依赖KVM；当前Crafter/MiniHack/BabyAI视觉依赖均未装。MiniHack/NLE含本地编译组件；最新版MiniGrid要求3.11+，不能直接替换官方历史BabyAI版本。'),
      'EmbodiedBench':('受阻（当前未部署）','缺AI2-THOR/Habitat或CoppeliaSim/PyRep及仿真资产；不是纯Python基准。EGL/X显示链路尚未验证。'),
      'BFCL-V4':('可行（优先轻量候选，需安装）','bfcl-eval要求Python>=3.10，与当前版本兼容；当前未安装。离线多轮函数执行可本地部署，V4 web_search不满足完全离线条件。'),
      'AppWorld':('可行（需独立Python3.11+环境）','当前3.10不满足版本；需解包官方代码并预置任务数据库。官方四分区为train/dev/test_normal/test_challenge，运行本地模拟API不要求Docker或外部应用账户。'),
      'Terminal-Bench 2.0':('受阻（当前容器）','缺Docker兼容运行时/服务及任务镜像；需Harbor与隔离执行环境，不能用普通子进程冒充官方容器基准。')}
    benchmarks=[{**r,'decision':decisions[r['name']][0],'blocking_or_setup_details':decisions[r['name']][1],
        'benchmark_episode_executed':False,'evidence_level':'official dependency review + current-container prerequisite probe; not end-to-end benchmark acceptance'} for r in requirements['benchmarks']]
    summary={'time':time.time(),'status':'probe_complete_waiting_for_user_benchmark_decision','A_status':'completed_and_sealed',
       'B_status':closure['status'],'B_completed_R1_games':closure['completed_R1_games'],'H20_holders_retained':5,'B_running_collection_processes':0,
       'remote_probe':raw,'remote_probe_archive':{k:receipt[k] for k in ['archive_sha256','archive_size','full_oss_readback_verified']},
       'models':models,'benchmarks':benchmarks,
       'package_metadata':[ {k:r.get(k) for k in ['package','version','requires_python','metadata_available']} for r in packages['packages']],
       'OSS_cache_query_scope':read(ROOT/'runs/probe_multimodal/oss-cache-scope.json'),
       'scope_limits':['No pretrained VLM weights downloaded or loaded.','No benchmark rollout, large asset download or training started.',
        'Feasible means dependency/architecture route exists; no benchmark has passed end-to-end acceptance in this probe.',
        'Tiny parity test uses ordinary synthetic text IDs, not acceptance of a real model chat-template neutral prefix.',
        'No runtime/socket is installed; CAP_SYS_ADMIN and successful mount/user namespace probes do not establish nested Docker support.',
        'Jindo statvfs reports a synthetic ~8EiB size; it is not verified usable quota.',
        'Remote probe runtime excludes collection shutdown, local metadata preparation and documentation/push wall time.'],
       'next_action':'Await user decision. Do not automatically start downloads, training or benchmark rollout.',
       'retail_independent_test_accessed':False}
    target=EV/'probe-summary.json';target.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    archived=asset(target);(EV/'probe-archive.json').write_text(json.dumps(archived,indent=2)+'\n')
    print(json.dumps({'remote_probe_seconds':raw['total_elapsed_seconds'],'tiny_max_logit_error':raw['vlm'].get('max_logit_error'),'summary_sha256':archived['sha256'],'readback_verified':archived['full_readback_verified']}))
if __name__=='__main__':main()
