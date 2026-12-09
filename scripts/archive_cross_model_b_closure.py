"""Preserve B's partial experiment without turning cancellation into a failure."""
import hashlib,json,sys,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset
EV=ROOT/'evidence/alfworld/cross_model'

def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    progress=read(RUN/'B-user-closure-progress.json');assert progress['B_actor_stop_verified_slots']==[1,2,3,4,5]
    protocol=read(RUN/'protocol.json');archives=[];games={};eval_ids={'valid_seen':set(),'valid_unseen':set(),'train':set()};invalid=[]
    for file in sorted((RUN/'jobs').glob('*/plan.json')):
        plan=read(file);spec=plan.get('spec') or {}
        if not plan['id'].startswith('cross-b-'):continue
        assert (file.parent/'retrieval.json').exists(),('Unretrieved B job',file.parent.name)
        receipt=read(file.parent/'retrieval.json');archive=file.parent/'output.tar.gz'
        assert receipt['full_oss_readback_verified'] and sha(archive)==receipt['archive_sha256']
        assert archive.stat().st_size==receipt['archive_size']
        count=0
        for p in (file.parent/'retrieved/output').glob('*.json'):
            if len(p.stem)!=64:continue
            try:row=read(p)
            except (ValueError,OSError):invalid.append(str(p.relative_to(RUN)));continue
            if 'task_id' not in row:continue
            assert row['model']=='B' and row['model_revision']==protocol['models']['B']['revision']
            count+=1
            if spec.get('operation')=='collect':
                assert row['task_id'] in protocol['train_r1_order'] and row['task_id'] not in games
                games[row['task_id']]=p
            elif spec.get('operation')=='eval':
                split=spec['split'];assert row['task_id'] not in eval_ids[split];eval_ids[split].add(row['task_id'])
        archives.append({'job':plan['id'],'slot':plan['slot'],'archive_object':plan['archive_object'],
            'result_object':plan['result_object'],'sha256':receipt['archive_sha256'],'size':receipt['archive_size'],
            'exit_code':receipt['exit_code'],'full_oss_readback_verified':True,'complete_task_rows':count,
            'role':spec.get('operation',spec.get('stage'))})
    assert len(eval_ids['valid_seen'])==len(eval_ids['valid_unseen'])==92 and len(eval_ids['train'])==64
    assert set(protocol['train_r1_order'][:256])<=games.keys()
    assert not set(games)&set(protocol['train_r2_order'])
    for split in ['valid_seen','valid_unseen']:
        assert eval_ids[split]==set(protocol['eval'][split]['task_ids']) and not set(games)&eval_ids[split]
    index=RUN/'B-user-closure-index.json'
    value={'time':time.time(),'status':'voluntary_strategy_shift_closed_during_R1_expansion',
        'model':{k:protocol['models']['B'][k] for k in ['repo_id','revision']},
        'reason':'主实验转向最新多模态/现代基准策略调整；主动暂停收尾，不代表模型失败或门控失败。',
        'completed_R1_games':len(games),'original_expansion_target':512,'first256_strict_wake_states':105,
        'first256_flipped_games':75,'train64_gate':read(RUN/'B-train-gate.json'),
        'bare_complete_episodes':{k:len(eval_ids[k]) for k in ['valid_seen','valid_unseen']},
        'B_training_or_further_evaluation_started':False,'B_blind_scores_opened_for_decisions':False,
        'remaining_B_actor_or_client_processes':0,'H20_holders_retained':5,
        'GPU_release_superseded_by_latest_user_instruction':True,'source_archive_count':len(archives),
        'source_archive_bytes':sum(x['size'] for x in archives),'source_archives':archives,
        'incomplete_files_preserved_and_not_counted':invalid,
        'sample_identity_sha256':hashlib.sha256(('\n'.join(sorted(games))+'\n').encode()).hexdigest(),
        'A_status':'completed_and_sealed','retail_independent_test_accessed':False}
    index.write_text(json.dumps(value,indent=2)+'\n')
    bundle=RUN/'B-user-closure-metadata.tar.gz'
    sources=[index,RUN/'B-user-closure.json',RUN/'B-user-closure-progress.json',RUN/'B-train-gate.json',RUN/'B-model-assets.json',EV/'B-r1-initial256.json']
    sources += [RUN/f'jobs/slot{i:02d}-cross-b-user-closure-s{i}-v1/retrieved/output/B-stop-verification.json' for i in range(1,6)]
    with tarfile.open(bundle,'w:gz') as t:
        for p in sources:t.add(p,arcname=str(p.relative_to(ROOT)))
    archived=asset(bundle);index_asset=asset(index)
    public={k:v for k,v in value.items() if k!='source_archives'}
    public['source_archives']=[{k:v for k,v in r.items() if k not in ['archive_object','result_object']} for r in archives]
    public['closure_metadata_archive']={k:archived[k] for k in ['sha256','size','full_readback_verified']}
    public['closure_index_archive']={k:index_asset[k] for k in ['sha256','size','full_readback_verified']}
    (EV/'B-user-closure.json').write_text(json.dumps(public,indent=2)+'\n')
    (RUN/'B-user-closure-archive.json').write_text(json.dumps({'metadata':archived,'index':index_asset},indent=2)+'\n')
    dynamic=read(RUN/'B-dynamic-collection.json');dynamic.update(phase='user_strategy_shift_closed',completed_games=len(games),time=time.time());(RUN/'B-dynamic-collection.json').write_text(json.dumps(dynamic,indent=2)+'\n')
    pipeline=read(RUN/'pipeline-status.json');pipeline.update(time=time.time(),phases={'A':'completed_and_sealed','B':'user_strategy_shift_closed'},new_GPU_submissions=0);(RUN/'pipeline-status.json').write_text(json.dumps(pipeline,indent=2)+'\n')
    print(json.dumps({k:public[k] for k in ['completed_R1_games','source_archive_count','source_archive_bytes','remaining_B_actor_or_client_processes','H20_holders_retained','closure_metadata_archive']}))
if __name__=='__main__':main()
