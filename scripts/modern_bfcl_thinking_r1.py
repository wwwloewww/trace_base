"""Independent 14B Thinking R1 collection; no training, dev, test or old pool edits."""
import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

BASE=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
REVISION='40c069824f4251a91eefaf281ebe4c544efd3e18'
SEEDS=(17,100017,200017)


def configure(code_root):
    sys.path[:0]=[str(code_root/'src'),str(BASE/'vendor/bfcl-2026.3.23'),str(Path(__file__).resolve().parent)]
    os.environ['BFCL_PROJECT_ROOT']=str(BASE/'runtime/bfcl');os.environ['TZ']='UTC';time.tzset()
    from dormant_kv.benchmark_data import freeze_manifest
    from modern_collect_bfcl import sha
    config=json.loads(os.environ['MODERN_BFCL_THINKING_R1_CONFIG'])
    definition=config['definition'];protocol=config['protocol'];admission=config['admission']
    split=definition['split'];source=BASE/'data/bfcl_v4_mt/bfcl_v4_mt_split.json'
    if (protocol['model_revision']!=REVISION or protocol['thinking'] is not True or protocol['step_token_cap']!=1024
            or protocol['task_decode']!={'temperature':.6,'top_p':.95,'top_k':20}
            or protocol['reflection_temperature']!=.7 or protocol['reflection_seeds']!=list(SEEDS)
            or protocol['maximum_rollback_depth']!=2 or protocol['target_wake']!=160
            or protocol['shards']!=8 or protocol['auto_training'] is not False):
        raise PermissionError('Not the approved fixed Thinking R1 protocol')
    if (admission['status']!='complete' or admission['BFCL_selected_model']!='14B'
            or not admission['bfcl']['14B']['admitted'] or admission['dev_tasks_read'] or admission['test_tasks_read']
            or not all(r['full_oss_readback_verified'] for r in admission['source_receipts'].values())):
        raise PermissionError('A complete admitted fourteen-billion Thinking probe is required')
    if sha(source)!=definition['cohort']['source_split_sha256']:raise ValueError('Original split changed')
    if hashlib.sha256(__import__('dormant_kv.benchmark_data',fromlist=['canonical']).canonical(split)).hexdigest()!=protocol['main4_split_sha256']:
        raise ValueError('Main-four split changed')
    counts={role:len(rows) for role,rows in split['roles'].items()}
    if counts!={'train_r1':320,'train_r2':160,'dev':120,'test':200}:raise ValueError('Unexpected role counts')
    role_sets=[{r['id'] for r in rows} for rows in split['roles'].values()]
    if any(len(ids)!=len(rows) for ids,rows in zip(role_sets,split['roles'].values())) or sum(map(len,role_sets))!=len(set.union(*role_sets)):
        raise ValueError('Main-four role identities overlap')
    if any(r['category']=='Composite' for rows in split['roles'].values() for r in rows):raise ValueError('Composite is excluded')
    scope=BASE/'results/bfcl-main4-thinking-r1-v1'/REVISION
    scope.mkdir(parents=True,exist_ok=True)
    protocol_sha=freeze_manifest(scope/'protocol.json',protocol)
    freeze_manifest(scope/'main4-split.json',split);freeze_manifest(scope/'probe-admission.json',admission)
    return config,scope,protocol_sha,source


def pending_rows(scope,rows,number):
    result=[]
    for row in rows:
        needed=True
        for prior in range(number):
            file=scope/'status'/f'pass{prior}'/(row['id']+'.json')
            if not file.exists():raise ValueError('Previous global pass has missing outcomes')
            r=json.loads(file.read_text())
            if r['root_success'] or r['strict_flip']:needed=False;break
        if needed:result.append(row)
    return result


def collect(a,config,scope,protocol_sha,source):
    from dormant_kv.benchmark_data import SealedTaskStore
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.benchmark_pools import branch_candidates
    from dormant_kv.bfcl_env import run_episode,visible_reply,serializable_details
    from modern_collect_bfcl import write,sha,archive_chunk
    from modern_bfcl_thinking_probe import carrier_check
    import torch
    torch.set_num_threads(2)
    if not 0<=a.shard<8:raise ValueError('Expected one of eight fixed shards')
    approved_pending=None
    if a.reflection_pass:
        proof=json.loads((scope/f'pass{a.reflection_pass}-proof.json').read_text())
        if (proof.get('approved_reflection_pass')!=a.reflection_pass or proof.get('protocol_sha256')!=protocol_sha
                or proof.get('previous_global_scan_complete')is not True or proof.get('target_wake_unmet')is not True):
            raise PermissionError('Additional reflection pass lacks a completed global scan gate')
        approved_pending=proof.get('remaining_failed_task_ids')
    cohort=config['definition']['split']['roles']['train_r1']
    if approved_pending is not None:
        allowed={r['id'] for r in cohort}
        if (len(set(approved_pending))!=len(approved_pending) or not set(approved_pending)<=allowed
                or len(approved_pending)!=proof['remaining_failed_tasks']):raise ValueError('Frozen remaining-failure identities changed')
        remaining=set(approved_pending);selected=[r for r in cohort if r['id'] in remaining][a.shard::8]
    else:selected=pending_rows(scope,cohort,a.reflection_pass)[a.shard::8]
    output=Path(os.environ['TRACE_JOB_OUTPUT']);directory=scope/f'pass{a.reflection_pass}'/f'shard{a.shard:02d}-of-08'
    directory.mkdir(parents=True,exist_ok=True)
    if not selected:
        write(output/'thinking-r1-complete.json',{'passed':True,'tasks':0,'rows':[],'chunks':[],
            'reflection_pass':a.reflection_pass,'shard':a.shard,'protocol_sha256':protocol_sha,'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0})
        return
    class Policy(LocalBenchmarkPolicy):
        def generate(self,*args,**kwargs):
            kwargs['max_new_tokens']=min(kwargs.get('max_new_tokens') or 1024,1024)
            return super().generate(*args,**kwargs)
    policy=Policy('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/B',thinking=True)
    preflight=carrier_check(policy);write(output/'thinking-carrier-check.json',preflight)
    source_rows={r['task']['id']:r for r in SealedTaskStore(source.parent,source).load('train_r1')}
    probe_cohort=config['definition']['cohort']['tasks'];probe_location={r['id']:i%3 for i,r in enumerate(probe_cohort)}
    chunks=json.loads(os.environ['MODERN_COLLECTION_CHUNKS']);pending=[];receipts=[];summaries=[];start=time.time()
    def trigger(episode):
        turn=episode['grade'].get('failure_turn');choices=[i for i,s in enumerate(episode['steps']) if turn is None or s['turn']==turn]
        if not choices:raise ValueError('Failure has no observed decision state')
        errors=[i for i in choices if episode['steps'][i].get('parse_error') or not episode['steps'][i].get('think_closed',True)]
        return (errors or choices)[0]
    for item in selected:
        row=source_rows[item['id']];case=directory/item['id'];case.mkdir(exist_ok=True);done=case/'completed.json'
        if done.exists():summary=json.loads(done.read_text())
        else:
            rootfile=case/'root.json';canonical=scope/'roots'/(item['id']+'.json');probe=None
            if item['id'] in probe_location:
                probe=BASE/'probes/bfcl-main4-thinking-v1'/REVISION/f"shard{probe_location[item['id']]:02d}-of-03"/item['id']
                receipt=json.loads((probe/'completed.json').read_text())
                if receipt['model_revision']!=REVISION or receipt['thinking'] is not True or receipt['step_token_cap']!=1024:
                    raise ValueError('Probe cache is not the matching frozen policy')
            source_kind='new_train_root'
            if rootfile.exists():root=json.loads(rootfile.read_text());source_kind='resumed_case'
            elif canonical.exists():root=json.loads(canonical.read_text());source_kind='cached_train_root'
            elif a.reflection_pass:
                owner=next(i%8 for i,r in enumerate(cohort) if r['id']==item['id'])
                original=scope/'pass0'/f'shard{owner:02d}-of-08'/item['id']/'root.json'
                root=json.loads(original.read_text());source_kind='recovered_original_train_root'
            elif probe is not None:root=json.loads((probe/'root.json').read_text());source_kind='verified_matching_thinking_probe'
            else:root=serializable_details(run_episode(row['task'],row['answer'],policy,seed=17))
            if root['task_id']!=item['id'] or a.reflection_pass and root['success']:
                raise ValueError('A later scan must reuse the original still-failed root')
            if not rootfile.exists():write(rootfile,root)
            if not canonical.exists():write(canonical,root)
            wake=[];dorm=[];attempts=0;flipped=False;reused=False
            if a.reflection_pass==0 and probe is not None:
                r=json.loads((probe/'completed.json').read_text());attempts=r['branches_attempted'];flipped=r['strict_flip'];reused=True
                candidates=json.loads((probe/'pool-candidates.json').read_text());wake=candidates['wake'];dorm=candidates['dorm']
                for file in probe.glob('*.json'):
                    if file.name not in ('completed.json','root.json','pool-candidates.json'):shutil.copyfile(file,case/file.name)
            elif not root['success']:
                current=root;seed=SEEDS[a.reflection_pass]
                for depth in (1,2):
                    index=trigger(current);state=current['steps'][index];attempts+=1
                    observed=[{'action':visible_reply(s['text']) if s.get('think_closed',True) else '',
                        'tool_results':s.get('execution_results',[])} for s in current['steps'][index:] if s['turn']==state['turn']]
                    reflection=policy.generate([{'role':'system','content':'Reflect on this failed tool-use attempt. Give one concise corrective strategy using only conversation and observed tool evidence. Do not invent hidden expected answers.'},
                        {'role':'user','content':json.dumps({'visible_state':state['messages'],'available_tools':state['tools'],'observed_failed_continuation':observed,'failure_type':current['grade'].get('error_type')},ensure_ascii=False)}],seed=seed+depth,sample=True,temperature=.7)
                    write(case/f'reflection-{depth}.json',reflection);guidance=visible_reply(reflection['text']) if reflection['think_closed'] else ''
                    if not guidance:break
                    branch=serializable_details(run_episode(row['task'],row['answer'],policy,seed=seed,prefix_steps=current['steps'][:index],reflection=guidance))
                    file=case/f'branch-{depth}.json';write(file,branch)
                    if branch['success']:
                        wake,dorm=branch_candidates(branch,policy,source_split='train_r1',root_success=False,source_sha256=sha(file));flipped=True;break
                    current=branch
            write(case/'pool-candidates.json',{'wake':wake,'dorm':dorm})
            summary={'task_id':item['id'],'category':item['category'],'source_split':'train_r1','model_revision':REVISION,
                'root_success':root['success'],'root_source':source_kind,'strict_flip':flipped,'branches_attempted':attempts,
                'wake_candidates':len(wake),'dorm_candidates':len(dorm),'matching_probe_reflection_reused':reused,
                'reflection_pass':a.reflection_pass,'reflection_seed':SEEDS[a.reflection_pass],'protocol_sha256':protocol_sha}
            write(done,summary)
        if summary['protocol_sha256']!=protocol_sha or summary['reflection_pass']!=a.reflection_pass:raise ValueError('Completed case identity changed')
        write(scope/'status'/f'pass{a.reflection_pass}'/(item['id']+'.json'),summary)
        summaries.append(summary);pending.append(case);print(json.dumps(summary),flush=True)
        if len(pending)==5 or len(summaries)==len(selected):
            number=len(receipts);receipts.append(archive_chunk(directory,pending,directory/f'chunk-{number:03d}.tar.gz',chunks[number]));pending=[]
            write(output/'thinking-r1-progress.json',{'tasks_completed':len(summaries),'tasks':len(selected),'rows':summaries,'chunks':receipts})
    write(output/'thinking-r1-complete.json',{'passed':True,'tasks':len(selected),'rows':summaries,'chunks':receipts,
        'reflection_pass':a.reflection_pass,'shard':a.shard,'shards':8,'protocol_sha256':protocol_sha,'model_revision':REVISION,
        'carrier_check':preflight,'elapsed_seconds':time.time()-start,'dev_tasks_read':0,'test_tasks_read':0,'paid_API_requests':0})


def audit(a,config,scope,protocol_sha):
    from modern_collect_bfcl import write,archive_chunk
    from dormant_kv.benchmark_data import freeze_manifest
    from dormant_kv.benchmark_pools import balanced_dorm
    from dormant_kv.benchmark_training import validate_pools
    amendment=json.loads(os.environ['MODERN_BFCL_ADMISSION_AMENDMENT']) if os.environ.get('MODERN_BFCL_ADMISSION_AMENDMENT') else None
    epochs=1;amendment_sha=None
    if amendment is not None:
        from dormant_kv.bfcl_admission import validate_amendment,r1_epochs,AMENDMENT_SHA,ORIGINAL_PROTOCOL_SHA
        validate_amendment(amendment,split_sha=config['protocol']['main4_split_sha256'])
        if protocol_sha!=ORIGINAL_PROTOCOL_SHA:raise PermissionError('Amendment belongs to another original protocol')
        amendment_sha=freeze_manifest(scope/'admission-amendment-v2.json',amendment)
        if amendment_sha!=AMENDMENT_SHA:raise ValueError('Admission amendment changed')
    cohort=config['definition']['split']['roles']['train_r1'];ids={r['id'] for r in cohort};pending=set(ids);successful={};records=[];recovered=[]
    for number in range(a.reflection_pass+1):
        ordered=[r['id'] for r in cohort if r['id'] in pending];owners={identifier:index%8 for index,identifier in enumerate(ordered)}
        for identifier in sorted(pending):
            index_file=scope/'status'/f'pass{number}'/(identifier+'.json')
            case=scope/f'pass{number}'/f'shard{owners[identifier]:02d}-of-08'/identifier
            if index_file.exists():r=json.loads(index_file.read_text())
            else:
                source=case/'completed.json';data=source.read_bytes();r=json.loads(data)
                if (r['task_id']!=identifier or r['source_split']!='train_r1' or r['protocol_sha256']!=protocol_sha
                        or r['model_revision']!=REVISION or r['reflection_pass']!=number):
                    raise ValueError('Completed case cannot restore an index with a different identity')
                write(index_file,r)
                if json.loads(index_file.read_text())!=r:raise OSError('Restored outcome index did not read back identically')
                recovered.append({'task_id':identifier,'reflection_pass':number,'completed_case_sha256':hashlib.sha256(data).hexdigest(),'model_calls':0})
            if (r['task_id']!=identifier or r['source_split']!='train_r1' or r['protocol_sha256']!=protocol_sha
                    or r['model_revision']!=REVISION or r['reflection_pass']!=number):raise ValueError('Global collection identity mismatch')
            records.append(r)
            if r['root_success'] or r['strict_flip']:pending.remove(identifier)
            if r['strict_flip']:
                successful[identifier]=json.loads((case/'pool-candidates.json').read_text())
    def unique(rows):
        values={}
        for r in rows:
            if r['task_id'] not in ids or r['source_split']!='train_r1':raise ValueError('Candidate outside R1')
            values.setdefault((r['task_id'],r['prompt_sha256']),r)
        return sorted(values.values(),key=lambda r:hashlib.sha256(f"17:{r['task_id']}:{r['prompt_sha256']}".encode()).hexdigest())
    wake=unique([r for v in successful.values() for r in v['wake']]);dorm=unique([r for v in successful.values() for r in v['dorm']]);admitted=None
    lower=(64 if a.reflection_pass==2 else 120) if amendment else 160
    for count in range(min(240,len(wake)),lower-1,-1):
        try:balanced=balanced_dorm(wake[:count],dorm)
        except ValueError:continue
        admitted={'wake_r1':wake[:count],'dorm_r1':balanced};break
    report={'passed':True,'through_pass':a.reflection_pass,'protocol_sha256':protocol_sha,'original_tasks':320,
        'task_seed_cases_completed':len(records),'strict_flipped_tasks':len(successful),'remaining_failed_tasks':len(pending),
        'unique_wake_candidates':len(wake),'unique_dorm_candidates':len(dorm),'model_revision':REVISION,
        'dorm_candidate_classes':dict(collections.Counter(r['action_class'] for r in dorm)),
        'wake_dorm_pool_admitted':admitted is not None,
        'status_indices_rebuilt_from_completed_cases':recovered,
        'dev_tasks_read':0,'test_tasks_read':0,'paid_API_requests':0,'automatic_training_started':False}
    if amendment:report.update(admission_amendment=amendment,admission_amendment_sha256=amendment_sha)
    if admitted is None:
        report['status']='three_passes_exhausted_target_unmet' if a.reflection_pass==2 else 'additional_seed_pass_required'
        if a.reflection_pass<2:
            # Create shared parents once, before independent workers write
            # their distinct files on the next globally approved scan.
            (scope/'status'/f'pass{a.reflection_pass+1}').mkdir(parents=True,exist_ok=True)
            for shard in range(8):(scope/f'pass{a.reflection_pass+1}'/f'shard{shard:02d}-of-08').mkdir(parents=True,exist_ok=True)
            next_proof={'approved_reflection_pass':a.reflection_pass+1,'protocol_sha256':protocol_sha,
                'previous_global_scan_complete':True,'target_wake_unmet':True,'remaining_failed_tasks':len(pending),
                'remaining_failed_task_ids':[r['id'] for r in cohort if r['id'] in pending]}
            proof_file=scope/f'pass{a.reflection_pass+1}-proof.json'
            if proof_file.exists():
                old=json.loads(proof_file.read_text())
                if any(old.get(k)!=v for k,v in next_proof.items()if k!='remaining_failed_task_ids'):
                    raise ValueError('Existing frozen next-pass proof differs from the completed scan')
                if 'remaining_failed_task_ids'in old and old['remaining_failed_task_ids']!=next_proof['remaining_failed_task_ids']:
                    raise ValueError('Existing frozen remaining-failure list changed')
            else:freeze_manifest(proof_file,next_proof)
    else:
        validate_pools(admitted,benchmark='bfcl',round_id=1,amendment=amendment,r1_through_pass=a.reflection_pass)
        directory=scope/('frozen-pools-v2' if amendment else 'frozen-pools');directory.mkdir(exist_ok=True);fingerprints={}
        gate_ref=None
        if amendment:
            from modern_collect_bfcl import sha
            epochs=r1_epochs(len(admitted['wake_r1']),a.reflection_pass,amendment)
            gate={'passed':True,'model':str(BASE.parent/'trace-cross-model-20261207/B'),'model_revision':REVISION,
                'thinking':True,'history_protocol':'history-clean-v1','split_sha256':config['protocol']['main4_split_sha256'],
                'split_manifest':str(scope/'main4-split.json'),'protocol_sha256':protocol_sha,
                'step_token_cap':1024,'probe_admission_sha256':sha(scope/'probe-admission.json'),
                'admission_amendment':amendment,'admission_amendment_sha256':amendment_sha}
            gatefile=scope/'base-selection-v2.json';gate_sha=freeze_manifest(gatefile,gate)
            gate_ref={'path':str(gatefile),'sha256':gate_sha}
        for name,rows in admitted.items():
            data=b''.join((json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode() for r in rows);file=directory/(name+'.jsonl')
            if file.exists() and file.read_bytes()!=data:raise ValueError('Frozen pool cannot change')
            if not file.exists():file.write_bytes(data)
            file.chmod(0o444);fingerprints[name]={'path':str(file),'sha256':hashlib.sha256(data).hexdigest(),'rows':len(rows)}
        proof={'benchmark':'bfcl','round':1,'protocol_sha256':protocol_sha,'model_revision':REVISION,'through_pass':a.reflection_pass,
            'pools':fingerprints,'all_requested_passes_complete':True,'strict_flipped_tasks':len(successful),'seed':17}
        if amendment:
            proof.update(admission_amendment=amendment,admission_amendment_sha256=amendment_sha,
                split_sha256=config['protocol']['main4_split_sha256'],base_selection=gate_ref,
                base_selection_sha256=gate_ref['sha256'],r1_through_pass=a.reflection_pass,r1_epochs=epochs)
        fingerprint=freeze_manifest(directory/'pool-manifest.json',proof)
        report.update(status='frozen',pools=fingerprints,pool_manifest_sha256=fingerprint,
            source_role='train_r1',all_requested_passes_complete=True,r1_epochs=epochs,base_selection=gate_ref,
            frozen_dorm_classes=dict(collections.Counter(r['action_class'] for r in admitted['dorm_r1'])),
            archive=archive_chunk(scope,[*directory.glob('*.jsonl'),directory/'pool-manifest.json',scope/'protocol.json',scope/'main4-split.json']+
                ([scope/'admission-amendment-v2.json',scope/'base-selection-v2.json',scope/'probe-admission.json'] if amendment else []),
                scope/('frozen-pools-v2.tar.gz' if amendment else 'frozen-pools.tar.gz'),json.loads(os.environ['MODERN_POOL_ARCHIVE'])))
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'thinking-r1-audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);p.add_argument('--mode',choices=('prepare','collect','audit'),default='collect')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--reflection-pass',type=int,choices=(0,1,2),default=0);a=p.parse_args()
    config,scope,protocol_sha,source=configure(a.code_root)
    if a.mode=='prepare':
        from modern_collect_bfcl import write
        write(Path(os.environ['TRACE_JOB_OUTPUT'])/'thinking-r1-prepared.json',{'passed':True,'protocol_sha256':protocol_sha,
            'tasks':320,'shards':8,'model_revision':REVISION,'dev_tasks_read':0,'test_tasks_read':0,'paid_API_requests':0,'models_loaded':0})
    elif a.mode=='collect':collect(a,config,scope,protocol_sha,source)
    else:audit(a,config,scope,protocol_sha)
