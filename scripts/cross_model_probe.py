"""Read-only worker reachability/capacity probe, no weights or benchmark data."""
import concurrent.futures,json,os,shutil,subprocess,urllib.request
from pathlib import Path

def main():
    out=Path(os.environ['TRACE_JOB_OUTPUT']);root=Path('/workspace/trace-base-closure-cuda')
    def get(item):
        name,url=item
        try:
            op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with op.open(url,timeout=25) as f:d=json.load(f)
            (out/(name+'.json')).write_text(json.dumps(d)+'\n');return {'name':name,'passed':True}
        except Exception as e:return {'name':name,'passed':False,'error_type':type(e).__name__,'http_code':getattr(e,'code',None)}
    urls=[('hf-qwen14','https://huggingface.co/api/models/Qwen/Qwen3-14B?blobs=true'),
        ('mirror-qwen14','https://hf-mirror.com/api/models/Qwen/Qwen3-14B?blobs=true'),
        ('ms-qwen14','https://modelscope.cn/api/v1/models/Qwen/Qwen3-14B/repo/files?Revision=master&Recursive=true'),
        ('ms-qwen25','https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-7B-Instruct/repo/files?Revision=master&Recursive=true')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:results=list(p.map(get,urls))
    usage=shutil.disk_usage(root);gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader'],capture_output=True,text=True,check=True)
    import torch,transformers
    (out/'probe.json').write_text(json.dumps({'probes':results,'disk_free':usage.free,'disk_total':usage.total,'gpu':gpu.stdout.strip(),
        'torch':torch.__version__,'transformers':transformers.__version__,'python':__import__('sys').version,'CPU_RAM_available':next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable'))})+'\n')
    print(json.dumps({'probes':results,'disk_free_GiB':usage.free/1024**3}),flush=True)

if __name__=='__main__':main()
