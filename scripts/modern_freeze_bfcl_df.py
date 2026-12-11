"""Freeze only the three final DF carriers after matched 46-update training."""
import argparse,json,os,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_decision_focused import GROUPS,POOL_SHA,VARIANT,validate_df_registry
    from dormant_kv.benchmark_training import logical_batches
    from dormant_kv.benchmark_data import freeze_manifest
    from modern_collect_bfcl import sha,write
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/bfcl-thinking-action-focused-v1')
    spec=json.loads(os.environ['MODERN_DF_FINAL_SPEC']);gate=spec['base_selection']
    if sha(Path(gate['path']))!=gate['sha256']:raise ValueError('DF base gate changed')
    gate_data=json.loads(Path(gate['path']).read_text());groups={}
    for key,name in GROUPS.items():
        source=spec['training'][key];directory=Path(source['checkpoint']).parent
        allowed=[base/'training'/key]+([base/'training/m1-clean9-recovery-v2',base/'training/m1-world4-recovery-v3']if key=='m1'else[])
        if directory not in allowed:raise ValueError('Unexpected DF training attempt')
        complete=json.loads((directory/'completed.json').read_text());config=json.loads((directory/'training.json').read_text())
        checkpoint=directory/'final.safetensors'
        if (not complete.get('passed')or complete['updates']!=46 or complete.get('experiment_variant')!=VARIANT
                or complete['pool_manifest_sha256']!=POOL_SHA or complete['base_selection_sha256']!=gate['sha256']
                or complete['checkpoint_sha256']!=sha(checkpoint)or complete['checkpoint_sha256']!=source['checkpoint_sha256']
                or source['archive'].get('full_oss_readback_verified')is not True
                or config.get('epochs')!=2 or config['seed']!=17 or config['skip_tokens']!=0
                or config['learning_rate']!=(.00005 if key.endswith('lora')else .0005)
                or config['warmup_steps']!=4 or config['min_lr_ratio']!=.1 or config['gradient_clip']!=1.
                or config['teacher']!='frozen_bare'or config['ema_alpha']!=0
                or config['wake_thought_weight']!=.05 or config['wake_decision_weight']!=1.
                or config['dorm_token_weight']!=1. or config['weight_normalization']!='original_completion_token_count'):
            raise ValueError('DF final carrier or approved recipe changed')
        draws=[json.loads(l)for l in (directory/'draws.jsonl').read_text().splitlines()if l]
        expected=[(step,rank,stream,index,17+step*8+rank)for step,batch in enumerate(logical_batches(key,91,epochs=2),1)for rank,stream,index in batch]
        actual=[(r['step'],r['logical_rank'],r['stream'],r['row_index'],r['seed'])for r in draws]
        if actual!=expected:raise ValueError('DF wake/dorm row order or sampling seeds changed')
        groups[name]={'kind':'lora'if key.endswith('lora')else'kv','path':str(checkpoint),
            'sha256':complete['checkpoint_sha256'],'final_checkpoint_only':True,'training_receipt_sha256':sha(directory/'completed.json')}
    registry={'benchmark':'bfcl','experiment_variant':VARIANT,'pool_manifest_sha256':POOL_SHA,
        'base_selection_sha256':gate['sha256'],'split_sha256':gate_data['split_sha256'],'groups':groups,
        'all_final_checkpoints_frozen':True,'dev_selection_used':False,'test_tasks_read':0}
    validate_df_registry(registry,base_sha=gate['sha256'],split_sha=gate_data['split_sha256'],root=base)
    fingerprint=freeze_manifest(base/'final-groups.json',registry)
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'df-final-groups-frozen.json',{'passed':True,'registry':registry,
        'final_manifest_sha256':fingerprint,'base_selection':gate,'test_released':False,'models_loaded':0,'test_tasks_read':0})


if __name__=='__main__':main()
