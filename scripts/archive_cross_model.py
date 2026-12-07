"""Archive only this new cross-model phase; never rewrites historical runs."""
import hashlib,json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset
from cross_model_train import logical_draws

EV=ROOT/'evidence/alfworld/cross_model'
def read(path):return json.loads(path.read_text())
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def training_evidence(model,group):
    identity=f'cross-{model.lower()}-train-{group}-v1'
    matches=[p for p in (RUN/'jobs').glob('*/plan.json') if read(p)['id']==identity];assert len(matches)==1
    folder=matches[0].parent;receipt=read(folder/'retrieval.json');assert receipt['exit_code']==0 and receipt['full_oss_readback_verified']
    out=folder/'retrieved/output';config=read(out/'training.json');completed=read(out/'completed.json');assert completed['passed']
    pools=config['pools'];n1=sum(1 for _ in (RUN/'pools'/model/'r1/wake_r1.jsonl').open());n2=sum(1 for _ in (RUN/'pools'/model/'r2/wake_r2.jsonl').open()) if group=='m2' else 0
    expected=[(step,rank,stream,index,17+step*8+rank) for step,draws in logical_draws(config['round'],group,n1,n2) for rank,stream,index in draws]
    rows=[json.loads(line) for line in (out/'draws.jsonl').read_text().splitlines()]
    assert [(r['step'],r['logical_rank'],r['stream'],r['row_index'],r['seed']) for r in rows]==expected
    wake=[{k:r[k] for k in ('step','logical_rank','stream','row_index','seed','prompt_sha256','teacher_prompt_sha256')} for r in rows if r['stream']=='wake_r1']
    steps=[json.loads(line) for line in (out/'steps.jsonl').read_text().splitlines()]
    assert [r['step'] for r in steps]==list(range(1,completed['updates']+1))
    import math
    assert all(math.isfinite(r[k]) for r in steps for k in ('loss','gradient_norm','lr'))
    evidence={'group':group,'model':model,'updates':completed['updates'],'learning_rate':config['learning_rate'],'seed':17,
        'teacher':config['teacher'],'ema_alpha':config['ema_alpha'],'skip_tokens':config['skip_tokens'],'physical_world_size':config['physical_world_size'],
        'logical_global_batch':config['logical_global_batch'],'trainable_parameters':config['trainable_parameters'],'hardware':config['hardware'],
        'warmup_steps':config['warmup_steps'],'min_lr_ratio':config['min_lr_ratio'],'gradient_clip':config['gradient_clip'],
        'samples_by_stream':{s:sum(r['stream']==s for r in rows) for s in sorted({r['stream'] for r in rows})},
        'legal_actions_by_stream':{s:sum(r['valid'] for r in rows if r['stream']==s) for s in sorted({r['stream'] for r in rows})},
        'final_checkpoint_sha256':completed['checkpoint_sha256'],'final_checkpoint_only':True,'draws_SHA256':hashlib.sha256((out/'draws.jsonl').read_bytes()).hexdigest(),
        'gradient_peak':max(r['gradient_norm'] for r in steps),'final_step':steps[-1],'full_oss_readback_verified':True,'producer_archive_sha256':receipt['archive_sha256']}
    if group=='m2':evidence['rollback']=read(out/'rollback.json')
    return evidence,wake

def main():
    results=read(EV/'results.json');training={};pools={}
    for model,summary in results['models'].items():
        if summary['status']=='stopped_by_predefined_train64_gate':continue
        training[model]={};matched=[]
        for group in ('unanchored-kv','m1','unanchored-lora','dormant-lora','m2'):
            training[model][group],wake=training_evidence(model,group)
            if group!='m2':matched.append(wake)
        assert all(wake==matched[0] for wake in matched),'Four groups must match actual wake records, not just planned seeds'
        training[model]['four_group_actual_wake_rows_order_seeds_and_prompts_matched']=True
        pools[model]={f'r{r}':read(RUN/'pools'/model/f'r{r}/manifest.json') for r in (1,2)}
    write(EV/'training-summary.json',training);write(EV/'pool-summary.json',pools)
    jobs=[]
    for plan in sorted((RUN/'jobs').glob('*/plan.json')):
        receipt=read(plan.parent/'retrieval.json');assert receipt['full_oss_readback_verified']
        metadata=read(plan);jobs.append({'id':metadata['id'],'slot':metadata['slot'],'archive_object':metadata['archive_object'],'result_object':metadata['result_object'],**receipt})
    write(EV/'execution-summary.json',{'jobs':jobs,'external_paid_API_calls':0,'new_GPU_cap':5,'historical_archives_modified':False,'retail_independent_test_accessed':False})
    paths=sorted(set(ROOT.glob('scripts/*cross_model*.py'))|set(ROOT.glob('scripts/dispatch_cross_preflight.py'))|set(ROOT.glob('tests/test_cross_model*.py')))
    paths += [ROOT/'README.md',ROOT/'docs/HANDOFF.md',ROOT/'docs/cross_model_reproduction.md',ROOT/'reports/alfworld_cross_model_llama31_qwen14b_results.md']
    paths += sorted(EV.glob('*.json'))
    for path in paths:assert path.is_file() and 'private' not in path.parts and path.suffix in ('.py','.md','.json')
    package=RUN/'final-records.tar.gz'
    with tarfile.open(package,'w:gz') as tar:
        for path in paths:tar.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
    record=asset(package,package.name);write(EV/'archive.json',{'records':record,'source_main':'6000047624e87b607bf351655671505ae180ccf6','files':[str(p.relative_to(ROOT)) for p in paths],
        'checkpoints':'per-model checkpoint assets and rollback payloads verified separately','weights_or_raw_rollouts_in_git':False,'full_oss_readback_verified':True})
    print(json.dumps({'archived':True,'records_sha256':record['sha256'],'training_actual_wake_alignment_verified':True}))

if __name__=='__main__':main()
