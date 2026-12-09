"""Bounded, weight-free probe in an existing H20 container. Never trains."""
import importlib.util, json, os, platform, shutil, subprocess, time, traceback
from pathlib import Path
START=time.monotonic()
OUT=Path(os.environ['TRACE_JOB_OUTPUT']);OUT.mkdir(parents=True,exist_ok=True)

def run(argv,timeout=8):
    try:
        r=subprocess.run(argv,capture_output=True,text=True,timeout=timeout)
        return {'exit_code':r.returncode,'stdout':r.stdout[-6000:],'stderr':r.stderr[-1500:]}
    except Exception as e:return {'error':type(e).__name__}

def infra():
    commands=['qemu-system-x86_64','docker','podman','singularity','apptainer','emulator','adb','chromium','chromium-browser','google-chrome','Xvfb','gcc','make','cmake','ffmpeg']
    status=Path('/proc/self/status').read_text(); cpu=Path('/proc/cpuinfo').read_text()
    caps={line.split(':')[0]:line.split(':',1)[1].strip() for line in status.splitlines() if line.startswith(('CapEff:','NoNewPrivs:','Seccomp:'))}
    paths={x:shutil.which(x) for x in commands}
    modules={}
    for x in ['playwright','minigrid','gymnasium','crafter','minihack','nle','appworld','bfcl_eval','ai2thor','habitat','pyrep','PIL']:
        try: modules[x]=importlib.util.find_spec(x) is not None
        except Exception:modules[x]=False
    disks={}
    for x in ['/tmp','/root','/workspace','/jindofs_temp','/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207']:
        try:
            d=shutil.disk_usage(x);disks[x]={'total':d.total,'used':d.used,'free':d.free}
        except Exception as e:disks[x]={'error':type(e).__name__}
    result={'python':platform.python_version(),'machine':platform.machine(),'kvm_exists':Path('/dev/kvm').exists(),
            'kvm_read_write':os.access('/dev/kvm',os.R_OK|os.W_OK),'virtualization_cpu_flag':any(x in cpu.split() for x in ['vmx','svm']),
            'commands':paths,'modules':modules,'capabilities':caps,'cap_sys_admin':bool(int(caps.get('CapEff','0'),16)&(1<<21)),'docker_socket':Path('/var/run/docker.sock').exists(),
            'disks':disks,'gpu':run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'])}
    if paths['docker']: result['docker_info']=run(['docker','info','--format','{{json .SecurityOptions}}'])
    if paths['podman']:result['podman_info']=run(['podman','info','--format','json'])
    result['kvm_listing']=run(['ls','-la','/dev/kvm'])
    result['mount_namespace_probe']=run(['unshare','--mount','true'])
    result['user_namespace_probe']=run(['unshare','--user','--map-root-user','true'])
    roots=[Path('/root/.cache/huggingface/hub'),Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207')]
    result['cached_model_directory_names']={str(p):[x.name for x in p.iterdir()][:40] if p.exists() else [] for p in roots}
    result['python_candidates']={x:shutil.which(x) for x in ['python3.11','python3.12','uv','conda']}
    return result

def browser_probe():
    html=OUT/'offline.html';html.write_text('<html><body style="background:white"><h1>H20 offline probe</h1><div style="background:blue;width:64px;height:64px"></div></body></html>')
    shot=OUT/'offline.png'
    code='''import json,sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage']); page=b.new_page(viewport={'width':320,'height':240}); page.goto(sys.argv[1]); page.screenshot(path=sys.argv[2]);print(json.dumps({'title':page.locator('h1').inner_text()})); b.close()
'''
    r=run([os.sys.executable,'-c',code,html.as_uri(),str(shot)],timeout=25)
    if not shot.exists():
        exe=next((shutil.which(x) for x in ['chromium','chromium-browser','google-chrome'] if shutil.which(x)),None)
        if exe:r['direct_chromium']=run([exe,'--headless','--no-sandbox','--disable-dev-shm-usage','--screenshot='+str(shot),'--window-size=320,240',html.as_uri()],timeout=25)
    r['screenshot_created']=shot.exists();r['screenshot_bytes']=shot.stat().st_size if shot.exists() else 0
    return r

def vlm():
    import torch,transformers
    r={'torch':torch.__version__,'transformers':transformers.__version__,'Qwen3VL_native':hasattr(transformers,'Qwen3VLForConditionalGeneration'),'Qwen2_5_VL_native':hasattr(transformers,'Qwen2_5_VLForConditionalGeneration')}
    from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig,Qwen3VLVisionConfig
    import inspect
    from transformers.models.qwen3_vl import modeling_qwen3_vl as source
    (OUT/'qwen3vl-source-check.txt').write_text(inspect.getsource(source.Qwen3VLTextModel.forward))
    torch.set_num_threads(2);torch.manual_seed(17)
    tc=Qwen3VLTextConfig(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=256,
       rope_parameters={'rope_type':'default','rope_theta':10000.,'mrope_section':[2,3,3],'mrope_interleaved':True},pad_token_id=0)
    vc=Qwen3VLVisionConfig(depth=2,hidden_size=32,intermediate_size=64,num_heads=4,patch_size=2,temporal_patch_size=1,spatial_merge_size=2,out_hidden_size=64,num_position_embeddings=16,deepstack_visual_indexes=[0,1])
    cfg=Qwen3VLConfig(text_config=tc.to_dict(),vision_config=vc.to_dict(),image_token_id=101,video_token_id=103,vision_start_token_id=100,vision_end_token_id=102)
    cfg._attn_implementation='sdpa';device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.synchronize()
    t=time.monotonic();m=Qwen3VLForConditionalGeneration(cfg).to(device=device,dtype=torch.float32).eval()
    prefix=torch.tensor([[3,4]*16],device=device);suffix=torch.tensor([[5,100,101,101,101,101,102,6,7]],device=device)
    grid=torch.tensor([[1,4,4]],device=device);pixels=torch.randn(16,12,device=device)
    pos,_=m.model.get_rope_index(input_ids=suffix,image_grid_thw=grid,attention_mask=torch.ones_like(suffix))
    prepos=torch.arange(32,device=device).view(1,1,32).expand(3,1,32)
    fullids=torch.cat([prefix,suffix],dim=1);fullpos=torch.cat([prepos,pos+32],dim=-1)
    deepstack=[]
    # Observe the native visual mask passed to each text layer; no model patch.
    def record(module,args,kwargs):
        mask=kwargs.get('visual_pos_masks')
        if mask is not None:deepstack.append({'length':mask.shape[-1],'visual_count':int(mask.sum()),'prefix_visual_count':int(mask[...,:32].sum()) if mask.shape[-1]>32 else None})
    hook=m.model.language_model.register_forward_pre_hook(record,with_kwargs=True)
    with torch.inference_mode():
        full=m(input_ids=fullids,position_ids=fullpos,attention_mask=torch.ones_like(fullids),pixel_values=pixels,image_grid_thw=grid,use_cache=True).logits[:,32:]
        pre=m(input_ids=prefix,position_ids=prepos,attention_mask=torch.ones_like(prefix),use_cache=True)
        segmented=m(input_ids=suffix,position_ids=pos+32,attention_mask=torch.ones_like(fullids),past_key_values=pre.past_key_values,
             cache_position=torch.arange(32,fullids.shape[-1],device=device),pixel_values=pixels,image_grid_thw=grid,use_cache=True).logits
    hook.remove()
    if device=='cuda':torch.cuda.synchronize()
    error=float((full-segmented).abs().max());elapsed=time.monotonic()-t
    r.update(device=device,dtype='float32',text_layers=2,vision_layers=2,prefix_tokens=32,position_ids_shape=list(pos.shape),image_tokens=4,deepstack_enabled=[0,1],
             max_logit_error=error,passed=error<1e-4,deepstack_prefix_isolated=any(x['length']==41 and x['prefix_visual_count']==0 and x['visual_count']==4 for x in deepstack),attention_classes=sorted({type(layer.self_attn).__name__ for layer in m.model.language_model.layers}),cuda_runtime=torch.version.cuda,micro_elapsed_seconds=elapsed,under_10_seconds=elapsed<10,deepstack_masks=deepstack,
             actual_image_forward=True,pretrained_weights_loaded=False,neutral_prefix_scope='synthetic ordinary text IDs in random tiny config; not a pretrained chat template acceptance test')
    return r

def main():
    result={'started_at':time.time(),'scope':'read-only/lightweight; no pretrained weights, no training, no benchmark rollout','infra':infra(),'browser':browser_probe()}
    try:result['vlm']=vlm()
    except Exception as e:result['vlm']={'passed':False,'error_type':type(e).__name__,'traceback':traceback.format_exc()[-6000:]}
    result['total_elapsed_seconds']=time.monotonic()-START
    (OUT/'h20-probe.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
