"""One existing train prefix: baseline critique, two candidate replies, critique.

No new environment rollout, no student model, no external LLM API. All raw
prefixes and outputs stay on Jindo and private OSS; control output is counts.
"""
import argparse,hashlib,io,json,os,re,sys,tarfile,time,urllib.request
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_tau2_user_contract import USER_CONTRACT,AUDIT_CLARIFIER,CONTRACT_SHA,PROFILE_SHA,append_system
    from modern_collect_bfcl import archive_chunk
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    spec=json.loads(os.environ['TAU2_CALIBRATION_SPEC']);source=spec['source']
    with urllib.request.urlopen(source['get'],timeout=120)as stream:data=stream.read()
    if len(data)!=source['bytes']or hashlib.sha256(data).hexdigest()!=source['sha256']:raise ValueError('Original train diagnostic archive changed')
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz')as archive:
        original=json.loads(archive.extractfile('retail-10-repeat0.json').read())
    final_assistant=next(m['content']for m in reversed(original['messages'])if m['role']=='assistant'and m.get('content'))
    final_generation=next(g for g in reversed(original['generations'])if g['role']=='user');wire=None
    journal=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/results/determinism-flash-v2-2b4590950b/shard0/model-generations.jsonl')
    for line in journal.read_text().splitlines():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        args=r.get('arguments',[])
        if (len(args)>1 and args[0]=='user'and args[1][-1].get('content')==final_assistant
                and r['result']['prompt_tokens']==final_generation['prompt_tokens']and r['result']['token_ids']==final_generation['token_ids']):
            wire=args[1];break
    if wire is None:raise ValueError('Exact existing simulator wire prefix was not found')
    scenario=re.search(r'<scenario>(.*?)</scenario>',wire[0]['content'],re.S).group(1)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False)
    if torch.cuda.mem_get_info()[0]<64*1024**3:raise RuntimeError('Need 64 GiB free for the single frozen 32B model')
    model=LocalBenchmarkPolicy('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/models/Qwen3-32B',thinking=False,max_new_tokens=1024)
    out=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/calibration/user-contract-v1');out.mkdir(parents=True,exist_ok=True)
    generations=[]
    def generate(messages,maximum=1024):
        r=model.generate(messages,seed=17,max_new_tokens=maximum);generations.append({'messages':messages,'result':r})
        (out/'generations.json').write_text(json.dumps(generations,ensure_ascii=False)+'\n')
        text=r['text'].replace('<|im_end|>','').replace('<|endoftext|>','').strip()
        if '<think>'in text or '<tool_call>'in text:raise ValueError('Invalid customer/auditor surface output')
        return text,r
    prompt=('Audit a customer simulator against its private scenario. Return only JSON with boolean '
        'hallucinated_overreach, constraint_violation, premature_stop, and a nonempty reasoning string. '+AUDIT_CLARIFIER)
    def audit(messages):
        text,r=generate([{'role':'system','content':prompt},{'role':'user','content':json.dumps({'scenario':scenario,'messages':messages},ensure_ascii=False)}],4096)
        if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
        value=json.loads(text)
        if any(type(value.get(k))is not bool for k in ('hallucinated_overreach','constraint_violation','premature_stop')):raise ValueError('Invalid calibration audit')
        return value
    baseline=audit(original['messages']);candidate=[]
    for repeat in range(2):
        text,r=generate(append_system(wire,USER_CONTRACT));candidate.append({'text':text,'token_ids':r['token_ids']})
    messages=[dict(m)for m in original['messages']];messages[-1]={**messages[-1],'content':candidate[0]['text']};candidate_audit=audit(messages)
    same=candidate[0]['token_ids']==candidate[1]['token_ids']
    passed=(baseline['constraint_violation']and same and not any(candidate_audit[k]for k in ('hallucinated_overreach','constraint_violation','premature_stop')))
    details={'task_id':'10','source_archive_sha256':source['sha256'],'existing_prefix_only':True,'new_environment_rollouts':0,
        'original_wire':wire,'baseline_audit':baseline,'candidate':candidate,'candidate_audit':candidate_audit,
        'user_contract':USER_CONTRACT,'contract_sha256':CONTRACT_SHA,'profile_sha256':PROFILE_SHA,'passed':passed}
    (out/'calibration.json').write_text(json.dumps(details,ensure_ascii=False)+'\n')
    archived=archive_chunk(out,[out/'generations.json',out/'calibration.json'],out/'calibration.tar.gz',spec['archive'])
    report={'passed':True,'calibration_passed':passed,'candidate_replies_identical':same,'baseline_flags':{k:v for k,v in baseline.items()if type(v)is bool},
        'candidate_flags':{k:v for k,v in candidate_audit.items()if type(v)is bool},'candidate_tokens':[len(r['token_ids'])for r in candidate],
        'contract_sha256':CONTRACT_SHA,'profile_sha256':PROFILE_SHA,'new_environment_rollouts':0,'paid_API_requests':0,'archive':archived}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-local-complete.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
