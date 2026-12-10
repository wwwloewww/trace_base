"""Freeze the actual final group artifacts, then release test only after full dev acceptance."""
import argparse
import json
import math
import os
import sys
from pathlib import Path


GROUPS={'Unanchored KV':'unanchored-kv','Dormant KV M1':'m1','Unanchored LoRA':'unanchored-lora',
        'Dormant LoRA':'dormant-lora','Offline SFT KV':'offline-sft-kv','Offline SFT LoRA':'offline-sft-lora'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--code-root',type=Path,required=True)
    parser.add_argument('--spec',type=Path);parser.add_argument('--release-test',action='store_true');a=parser.parse_args()
    if a.spec is None and 'MODERN_BFCL_FINAL_SPEC' not in os.environ:
        parser.error('--spec or MODERN_BFCL_FINAL_SPEC is required')
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write
    from dormant_kv.benchmark_data import freeze_manifest,canonical
    from dormant_kv.benchmark_final import validate_registry,validate_release
    from dormant_kv.benchmark_training import logical_batches
    from dormant_kv.bfcl_admission import validate_base_binding,r2_minimum
    spec=json.loads(a.spec.read_text()) if a.spec else json.loads(os.environ['MODERN_BFCL_FINAL_SPEC'])
    root=base/'data/bfcl_v4_mt';gatefile=root/'base-selection.json'
    if spec.get('base_selection'):
        gatefile=Path(spec['base_selection']['path'])
        if not gatefile.is_relative_to(base) or sha(gatefile)!=spec['base_selection']['sha256']:
            raise ValueError('Final base selection changed')
        root=gatefile.parent
    gate=json.loads(gatefile.read_text())
    gate_sha=sha(gatefile);split=root/'bfcl_v4_mt_split.json'
    if gate.get('admission_amendment'):split=Path(gate['split_manifest'])
    if not gate.get('passed') or sha(split)!=gate['split_sha256']:raise ValueError('Frozen base/split mismatch')
    import hashlib
    spec_sha=hashlib.sha256(canonical(spec)).hexdigest()
    spec_file=root/'execution-specs'/(('release-'if a.release_test else'final-')+spec_sha+'.json')
    freeze_manifest(spec_file,spec)
    def project(value):
        path=Path(value)
        if not path.is_relative_to(base):raise ValueError('Final artifact escaped project Jindo disk')
        return path
    if not a.release_test:
        poolfile=project(spec['r1_pool_manifest']['path'])
        if sha(poolfile)!=spec['r1_pool_manifest']['sha256']:raise ValueError('R1 pool manifest changed')
        pool=json.loads(poolfile.read_text());n1=pool['pools']['wake_r1']['rows']
        amendment,epochs,r2_epochs=validate_base_binding(gate,pool)
        lower=64 if amendment else 160
        if (pool['base_selection_sha256']!=gate_sha or not lower<=n1<=240
                or pool['pools']['dorm_r1']['rows']!=n1):raise ValueError('R1 pool not admitted')
        groups={'Bare':{'kind':'bare','sha256':gate_sha}};sources={};reference_wake=None
        def training(name,key,pool_sha,updates,parent_sha=None,n2=0):
            nonlocal reference_wake
            directory=project(spec['train_runs'][key]);complete=directory/'completed.json';config=directory/'training.json'
            record=json.loads(complete.read_text());settings=json.loads(config.read_text());checkpoint=directory/'final.safetensors'
            if (not record.get('passed') or record['group']!=key or record['updates']!=updates
                    or not record.get('final_checkpoint_only') or record['checkpoint_sha256']!=sha(checkpoint)
                    or record['pool_manifest_sha256']!=pool_sha or record['base_selection_sha256']!=gate_sha
                    or settings['ema_alpha']!=0 or settings['skip_tokens']!=0 or settings['seed']!=17
                    or settings['teacher']!='frozen_bare' or settings['warmup_steps']!=4
                    or settings.get('preserve_full_prompts') is not True or settings.get('rope_configuration_changed') is not False
                    or settings['min_lr_ratio']!=.1 or settings['gradient_clip']!=1.
                    or settings['learning_rate']!=(.00075 if key=='m2' else .0001 if key.endswith('lora') else .002)
                    or settings['loss']!=('completion_CE_including_EOS' if key.startswith('offline') else 'full_vocabulary_forward_KL')):
                raise ValueError('Training completion does not match the frozen final configuration')
            if parent_sha and settings['parent']['sha256']!=parent_sha:raise ValueError('M2 parent is not fixed final M1')
            logs=[json.loads(line) for line in (directory/'steps.jsonl').read_text().splitlines() if line]
            if ([r['step'] for r in logs]!=list(range(1,updates+1))
                    or any(not math.isfinite(r['gradient_norm']) or any(not math.isfinite(v) for v in r['loss_by_stream'].values()) for r in logs)):
                raise ValueError('Training logs are incomplete or nonfinite')
            expected_batches=list(logical_batches(key,n1,n2,epochs=r2_epochs if key=='m2' else epochs))
            if amendment and settings.get('epochs')!=(2 if key=='m2' else epochs):
                raise ValueError('Actual epochs differ from amended preregistration')
            draws=[json.loads(line) for line in (directory/'draws.jsonl').read_text().splitlines() if line]
            actual=[(r['step'],r['logical_rank'],r['stream'],r['row_index'],r['seed']) for r in draws]
            expected=[(step,rank,stream,index,17+step*8+rank) for step,batch in enumerate(expected_batches,1) for rank,stream,index in batch]
            if actual!=expected or [r['samples'] for r in logs]!=[len(batch) for batch in expected_batches]:
                raise ValueError('Actual logical draws differ from the exact matched schedule')
            if key!='m2':
                wake=[(r['step'],r['logical_rank'],r['row_index'],r['seed'],r['prompt_sha256']) for r in draws if r['stream']=='wake_r1']
                if reference_wake is None:reference_wake=wake
                elif wake!=reference_wake:raise ValueError('R1 groups did not share exact wake rows/order/seeds/prompts')
            if key=='m2':
                rollback=json.loads((directory/'rollback.json').read_text())
                if (rollback.get('bitwise_verified') is not True or rollback.get('exception_elements')!={'keys':0,'values':0}
                        or rollback['parent_sha256']!=parent_sha or rollback['child_sha256']!=sha(checkpoint)):
                    raise ValueError('M2 exact final-child rollback did not pass')
            groups[name]={'kind':'lora' if key.endswith('lora') else 'kv','path':str(checkpoint),
                'sha256':sha(checkpoint),'final_checkpoint_only':True,'training_receipt_sha256':sha(complete)}
            sources[name]={'training_config_sha256':sha(config),'step_log_sha256':sha(directory/'steps.jsonl')}
        for name,key in GROUPS.items():training(name,key,sha(poolfile),epochs*math.ceil(n1/4))
        bookfile=project(spec['playbook_manifest']);book=json.loads(bookfile.read_text())
        if (not book.get('passed') or book['source_pool_manifest_sha256']!=sha(poolfile)
                or book['generation_calls']!=1 or sha(project(book['path']))!=book['sha256']):raise ValueError('Playbook provenance mismatch')
        groups['Text Playbook']={k:book[k] for k in ['kind','path','sha256','rule_count','token_count']}
        if book.get('budget_exception') is not None:
            if sha(bookfile.parent/'single-generation.json')!=book.get('source_cache_sha256'):
                raise ValueError('Approved single playbook generation changed')
            groups['Text Playbook'].update({k:book[k] for k in ['budget_exception','source_cache_sha256','generation_calls']})
        audit_ref=spec['r2_collection_audit']
        audit_file=project(audit_ref['path']if isinstance(audit_ref,dict)else audit_ref)
        if isinstance(audit_ref,dict) and sha(audit_file)!=audit_ref['sha256']:raise ValueError('R2 audit report changed')
        r2audit=json.loads(audit_file.read_text());skip=None
        if (r2audit.get('all_requested_passes_complete') is not True or r2audit.get('original_training_tasks')!=(160 if amendment else 200)
                or r2audit.get('source_role')!='train_r2' or r2audit.get('base_selection_sha256')!=gate_sha
                or r2audit.get('parent_artifact_sha256')!=groups['Dormant KV M1']['sha256']
                or r2audit.get('archive',{}).get('full_oss_readback_verified') is not True):
            raise ValueError('Round-two collection has not completed with the fixed parent')
        if r2audit['status']=='m2_predefined_skip':
            if not 0<=r2audit['strict_r2_wake_count']<r2_minimum('bfcl',amendment=amendment,split_sha=gate['split_sha256']):
                raise PermissionError('R2 has reached admission and cannot be skipped')
            skip={'strict_r2_wake_count':r2audit['strict_r2_wake_count'],
                  'collection_receipt_sha256':r2audit['collection_receipt_sha256']}
        elif r2audit['status']=='frozen':
            r2poolfile=project(spec['r2_pool_manifest']['path'])
            if sha(r2poolfile)!=spec['r2_pool_manifest']['sha256']:raise ValueError('R2 pool manifest changed')
            r2pool=json.loads(r2poolfile.read_text());n2=r2pool['pools']['wake_r2']['rows']
            validate_base_binding(gate,r2pool)
            if n2<r2_minimum('bfcl',amendment=amendment,split_sha=gate['split_sha256']):raise PermissionError('R2 pool not admitted')
            training('Dormant KV M2','m2',sha(r2poolfile),math.ceil((r2_epochs or 1.1)*n2/2),groups['Dormant KV M1']['sha256'],n2)
        else:raise PermissionError('R2 coverage is unresolved; cannot freeze a smaller final matrix')
        final={'benchmark':'bfcl','groups':groups,'all_final_checkpoints_frozen':True,'base_selection_sha256':gate_sha,
            'split_sha256':gate['split_sha256'],'r1_pool_manifest_sha256':sha(poolfile),'training_sources':sources,
            'r2_collection_audit_sha256':sha(audit_file),
            'dev_selection_used':False,'test_tasks_read':0}
        if amendment:final['admission_amendment']=amendment
        if skip:final['m2_skip']=skip
        validate_registry(final,benchmark='bfcl',base_sha=gate_sha,split_sha=gate['split_sha256'])
        fingerprint=freeze_manifest(root/'final-groups.json',final)
        write(Path(os.environ['TRACE_JOB_OUTPUT'])/'final-groups-frozen.json',{'passed':True,'final_manifest_sha256':fingerprint,
            'groups':{k:v['sha256'] for k,v in groups.items()},'registry':final,'m2_skip':skip,'test_released':False,
            'execution_spec':{'path':str(spec_file),'sha256':spec_sha}})
        return
    finalfile=root/'final-groups.json';final=json.loads(finalfile.read_text())
    groups=validate_registry(final,benchmark='bfcl',base_sha=gate_sha,split_sha=gate['split_sha256'])
    expected={r['id'] for r in json.loads(split.read_text())['roles']['dev']};proofs={}
    if set(spec['dev_summaries'])!=set(groups):raise PermissionError('Every final group needs full dev acceptance')
    for name,entry in groups.items():
        reports=[];proofs[name]=[]
        for filename in spec['dev_summaries'][name]:
            file=project(filename);report=json.loads(file.read_text());reports.append(report);proofs[name].append(sha(file))
            if (report.get('passed') is not True or report['group']!=name or report['role']!='dev'
                    or report['artifact_sha256']!=entry['sha256'] or report['final_manifest_sha256']!=sha(finalfile)
                    or report['split_sha256']!=gate['split_sha256'] or report['paid_API_requests']!=0
                    or any(c.get('full_oss_readback_verified') is not True for c in report['chunks'])):
                raise PermissionError('Development artifact or archive acceptance failed')
        identities=[r['task_id'] for report in reports for r in report['rows']]
        if len(identities)!=len(expected) or set(identities)!=expected:raise PermissionError('Development task coverage is incomplete or duplicated')
        if entry['kind']!='bare' and sha(project(entry['path']))!=entry['sha256']:raise ValueError('Final artifact changed after dev')
    release={'split_sha256':gate['split_sha256'],'final_manifest_sha256':sha(finalfile),
        'all_final_checkpoints_frozen':True,'dev_engineering_checks_passed':True,
        'final_groups':{k:v['sha256'] for k,v in groups.items()},'dev_summary_sha256':proofs,
        'test_passes_authorized':1,'test_tasks_read_before_release':0}
    if final.get('m2_skip'):release['m2_skip']=final['m2_skip']
    if final.get('admission_amendment'):release['admission_amendment']=final['admission_amendment']
    validate_release(release,final,registry_sha=sha(finalfile),split_sha=gate['split_sha256'])
    fingerprint=freeze_manifest(root/'test-release.json',release)
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'test-release-frozen.json',{'passed':True,'sha256':fingerprint,
        'release':release,'final_manifest_sha256':sha(finalfile),'groups':len(groups),'test_tasks_read':0,'authorized_paired_test_passes':1,
        'execution_spec':{'path':str(spec_file),'sha256':spec_sha}})


if __name__=='__main__':main()
