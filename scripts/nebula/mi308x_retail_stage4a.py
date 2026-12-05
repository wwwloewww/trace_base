"""Single-device frozen Qwen3-32B inference service for Stage 4-a, without training."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--api-base-url',default='')
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    import common_io
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from trace_base.student_actor import StudentActor
    from trace_base.student_mailbox import SignedStudentMailbox,readiness_mailbox
    from trace_base.student_rpc import serve_requests
    from trace_base.storage import digest
    from trace_base.rocm_sdpa import enable_explicit_kv_repeat
    assert torch.version.hip and torch.cuda.device_count()==1 and '308' in torch.cuda.get_device_name(0)
    torch.backends.cuda.enable_math_sdp(False);torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_mem_efficient_sdp(True)
    enable_explicit_kv_repeat()
    spec=json.loads((a.repo_dir/'stage4a.json').read_text());manifest=json.loads((a.repo_dir/'model-assets.json').read_text())
    assert manifest['revision']=='9216db5781bf21249d130ec9da846c4624c16137'
    assert len([n for n in manifest['files'] if n.endswith('.safetensors')])==17
    tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,trust_remote_code=False)
    started=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(a.model_dir,local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').requires_grad_(False).eval()
    report={'model_id':manifest['model_id'],'revision':manifest['revision'],'attention_backend':'efficient_sdpa',
            'loaded_allocated_bytes':torch.cuda.memory_allocated(),'loading_seconds':time.monotonic()-started,
            'device':torch.cuda.get_device_name(0),'runtime':torch.__version__,'batch_size':1,'requests':[]}
    def save(): (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    class Actor(StudentActor):
        def complete(self,request_id,messages,tools=None,**settings):
            start=time.monotonic();torch.cuda.reset_peak_memory_stats()
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                response=super().complete(request_id,messages,tools,**settings)
            generation=response['local_generation']
            generation['full_generated_text']=tok.decode(generation['token_ids'],skip_special_tokens=False)
            generation['elapsed_seconds']=time.monotonic()-start
            generation['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            generation['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
            return response
    actor=Actor(SimpleNamespace(backbone=model),tok,model_id=manifest['model_id'],revision=manifest['revision'],
        weight_manifest_hash=digest(manifest),use_prompt=False,max_context='model',enable_thinking=True,
        max_new_tokens=4096,sampling={'temperature':.6,'top_p':.95,'top_k':20})
    report['identity']=actor.identity;save()
    run=spec['run_id'];mailbox=SignedStudentMailbox(run,json.loads((a.repo_dir/'mailbox.json').read_text()),worker=True,reusable=True)
    readiness_mailbox(run,(a.repo_dir/'ready-url.txt').read_text(),worker=True).publish(
        0,{'protocol':2,'run_id':run,'status':'ready','student_identity':actor.identity},30)
    def progress(row):report['requests'].append(row);save()
    try:report.update(serve_requests(actor,mailbox,run_id=run,max_requests=9600,seconds=86400,
                                   progress=progress,generation_seconds=3600))
    finally:
        report['peak_allocated_bytes']=torch.cuda.max_memory_allocated();save()

if __name__=='__main__':main()
