"""Metadata-only inventory; never open task payloads or independent test manifests."""
import argparse,importlib.util,json,os,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    owner=Path('/jindofs_temp/users/PROJECT_USER_ID');workspace=Path('/workspace/trace-base-closure-cuda')
    configs=[]
    for pattern in ('*/config.json','*/*/config.json','*/*/*/config.json'):
        for path in owner.glob(pattern):
            if not any(x in str(path.parent).lower()for x in ('32b','teacher')):continue
            value=json.loads(path.read_text());configs.append({'directory':str(path.parent),
                'model_type':value.get('model_type'),'layers':value.get('num_hidden_layers'),
                'weight_shards':len(list(path.parent.glob('*.safetensors')))})
    packages={}
    for name in ['tau2','torch','transformers','litellm']:
        s=importlib.util.find_spec(name);packages[name]=s.origin if s else None
    vendor=[]
    for root in (owner,workspace):
        for pattern in ('*tau*','*/*tau*','*/*/*tau*'):
            vendor.extend(str(p)for p in root.glob(pattern)if p.is_dir())
    import torch
    free,total=torch.cuda.mem_get_info()
    result={'model_candidates':configs,'package_locations':packages,'tau_directory_candidates':sorted(set(vendor)),
        'owner_directories':[p.name for p in owner.iterdir()if p.is_dir()],
        'free_gpu_bytes':free,'total_gpu_bytes':total,'gpu':torch.cuda.get_device_name(0),
        'task_payloads_read':0,'independent_test_manifest_opened':False,'models_loaded':0,'paid_API_requests':0}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
