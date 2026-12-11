"""Bounded auditor check on the same archived original and repaired prefix."""
import argparse,hashlib,io,json,os,sys,tarfile,urllib.request
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_tau2_user_contract import AUDIT_SYSTEM,AUDIT_SHA,audit_payload
    from modern_collect_bfcl import archive_chunk
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    spec=json.loads(os.environ['TAU2_CALIBRATION_SPEC'])
    def read(item,member):
        with urllib.request.urlopen(item['get'],timeout=120)as stream:data=stream.read()
        if len(data)!=item['bytes']or hashlib.sha256(data).hexdigest()!=item['sha256']:raise ValueError('Archived calibration changed')
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz')as archive:return json.loads(archive.extractfile(member).read())
    original=read(spec['source'],'retail-10-repeat0.json');review=read(spec['review'],'calibration.json')
    import torch
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False)
    if torch.cuda.mem_get_info()[0]<64*1024**3:raise RuntimeError('Need 64 GiB free')
    model=LocalBenchmarkPolicy('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/models/Qwen3-32B',thinking=False,max_new_tokens=4096)
    import re
    scenario=re.search(r'<scenario>(.*?)</scenario>',review['original_wire'][0]['content'],re.S).group(1)
    out=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/calibration/auditor-role-v3');out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,reply in [('original',original['messages'][-1]['content']),('repaired',review['candidate'][0]['text'])]:
        messages=[dict(m)for m in original['messages']];messages[-1]={**messages[-1],'content':reply}
        wire=[{'role':'system','content':AUDIT_SYSTEM},{'role':'user','content':json.dumps(audit_payload(scenario,messages),ensure_ascii=False)}]
        r=model.generate(wire,seed=17,max_new_tokens=4096);text=r['text'].replace('<|im_end|>','').replace('<|endoftext|>','').strip()
        if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
        verdict=json.loads(text)
        if not isinstance(verdict.get('reasoning'),str)or any(type(verdict.get(k))is not bool for k in ('hallucinated_overreach','constraint_violation','premature_stop')):raise ValueError('Invalid audit schema')
        rows.append({'name':name,'messages':wire,'generation':r,'verdict':verdict});(out/'audit.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    flags=[{k:v for k,v in r['verdict'].items()if type(v)is bool}for r in rows]
    passed=any(flags[0].values())and not any(flags[1].values())
    archived=archive_chunk(out,[out/'audit.json'],out/'audit.tar.gz',spec['archive'])
    report={'passed':True,'calibration_passed':passed,'original_flags':flags[0],'repaired_flags':flags[1],'audit_sha256':AUDIT_SHA,'new_environment_rollouts':0,'paid_API_requests':0,'archive':archived}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-local-complete.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
