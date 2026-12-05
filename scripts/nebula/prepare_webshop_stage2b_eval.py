"""After all three trainings, stage only Step47 and prepare 300 fixed dev episodes."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_webshop_stage2b import ROOT,RUN,EV,GROUPS,prepare,stage_asset,verify
from prepare_webshop_job import write
from summarize_webshop_stage2b import training_summary

def main():
    verify();summary=training_summary();assert summary['all_training_complete']
    import torch
    from safetensors.torch import load_file
    assets={}
    for group in GROUPS:
        info=summary['groups'][group]['checkpoints']['47'];path=Path(info['path'])
        assert all(torch.isfinite(v).all() for v in load_file(path).values())
        assets[group]=stage_asset(path,'adapter.safetensors');assert assets[group]['sha256']==info['sha256']
        print(json.dumps({'group':group,'step47_uploaded_and_readback_verified':True}),flush=True)
    write(EV/'step47-checkpoints-oss.json',assets)
    from dormant_kv.webshop_env import TaskGate
    ids=TaskGate(ROOT/'manifests/webshop_stage1.json').manifest['dev_cohort']
    for group in GROUPS:
        offset=0
        for shard,gpus in enumerate([8]*12+[4]):
            items=ids[offset:offset+gpus];offset+=gpus;assert len(items)==gpus
            prepare(RUN/'eval'/group/f's{shard:02d}-a00',group,items=items,gpus=gpus,checkpoint=assets[group])
        assert offset==100
    write(EV/'evaluation-grid.json',{'jobs':39,'new_dev_episodes':300,'requested_gpus_if_concurrent':300,
        'all_training_finished_before_preparation':True,'checkpoint_step':47,'bare_and_W2_reruns':0,'test_sessions':0})

if __name__=='__main__':main()
