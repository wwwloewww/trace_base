"""Release only the five predeclared Step47 adapters after all training finishes."""
import json
from pathlib import Path
import sys
import oss2

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from summarize_webshop_w2 import training_summary,GROUPS
from prepare_webshop_w2 import ROOT,RUN,EV,PREFIX,prepare,verify
from prepare_webshop_job import bucket,sha,write

def main():
    verify();summary=training_summary();assert summary['all_training_complete']
    from safetensors.torch import load_file
    import torch
    b=bucket();assets={}
    for group in GROUPS:
        info=summary['groups'][group]['checkpoints']['47'];path=Path(info['path'])
        assert all(torch.isfinite(v).all() for v in load_file(path).values())
        digest=sha(path);assert digest==info['sha256']
        key=PREFIX+'assets/'+digest+'/adapter.safetensors'
        if not b.object_exists(key):
            oss2.resumable_upload(b,key,str(path),headers={'x-oss-meta-sha256':digest},
                multipart_threshold=32*1024*1024,part_size=16*1024*1024,num_threads=8)
        import hashlib
        h=hashlib.sha256();size=0;stream=b.get_object(key)
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block);size+=len(block)
        assert h.hexdigest()==digest and size==path.stat().st_size
        assets[group]={'object_key':key,'size':size,'sha256':digest,'step':47,'full_readback_verified':True}
    write(EV/'step47-checkpoints-oss.json',assets)
    from dormant_kv.webshop_env import TaskGate
    identifiers=TaskGate(ROOT/'manifests/webshop_stage1.json').manifest['dev_cohort']
    for group in GROUPS:
        offset=0
        for shard,gpus in enumerate([8]*12+[4]):
            items=identifiers[offset:offset+gpus];offset+=gpus
            assert len(items)==gpus
            folder=RUN/'eval'/group/f's{shard:02d}-a00'
            assert not folder.exists(),'Do not replace a prior prepared/submitted attempt'
            prepare(folder,group,eval_items=items,gpus=gpus,checkpoint=assets[group])
        assert offset==100
    write(EV/'evaluation-grid.json',{'episodes':500,'gpus_if_fully_concurrent':500,'jobs':65,
        'per_group_shard_gpus':[8]*12+[4],'step':47,'all_training_finished_before_grid_preparation':True,
        'bare_reused_without_rerun':True,'test_sessions_opened':0})

if __name__=='__main__':main()
