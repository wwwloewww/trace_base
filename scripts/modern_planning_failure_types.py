"""Summarize completed train-only planning failures from verified OSS bytes in memory."""
import argparse,collections,hashlib,io,json,os,re,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def final_json_diagnosis(episode):
    if episode['grade'].get('failure_type')!='invalid_plan_JSON':return None
    text=episode.get('final_text','');match=re.search(r'<JSON>\s*(.*?)\s*</JSON>',text,re.S);raw=match.group(1)if match else text
    try:json.loads(raw);error='none'
    except (ValueError,TypeError)as exc:error=exc.msg if isinstance(exc,json.JSONDecodeError)else type(exc).__name__
    objects=[];decoder=json.JSONDecoder()
    for start,c in enumerate(text):
        if c!='{':continue
        try:value,_=decoder.raw_decode(text[start:])
        except ValueError:continue
        if isinstance(value,dict):objects.append(value)
    shape=any(isinstance(obj.get('daily_plans'),list)for obj in objects)
    kind=('parseable_plan_shape_inside_other_text'if shape else'json_objects_without_required_plan_shape'if objects
          else'malformed_json_object'if '{'in text else'no_json_object_syntax')
    return {'kind':kind,'json_error':error,'expected_tag_pair':bool(match),'markdown_fence_present':'```'in text,
        'official_plan_tag_pair':bool(re.search(r'<plan>.*?</plan>',text,re.S)),
        'official_day_header_count':len(re.findall(r'(?im)^\s*Day\s+\d+\s*:',text)),
        'official_activity_line_count':len(re.findall(r'(?m)^\s*\d{2}:\d{2}\s*-\s*\d{2}:\d{2}\s*\|',text)),
        'parseable_daily_plans_shape_present':shape,'does_not_regrade_or_modify_the_original_output':True}


def analyze(size,thinking,thinking_output_cap=1536):
    if thinking_output_cap not in (1536,4096) or thinking_output_cap==4096 and (size!='14B' or not thinking):
        raise ValueError('Unsupported planning analysis profile')
    mode=('think4096' if thinking_output_cap==4096 else 'think') if thinking else 'no-think';name=f'dp-{size.lower()}-{mode}-reflect10'
    plan=Path(json.loads((ROOT/'runs/modern_benchmarks'/(name+'-job.json')).read_text())['plan'])
    receipt=json.loads((plan.parent/'retrieval.json').read_text())
    if receipt['exit_code']!=0 or not receipt.get('full_oss_readback_verified'):raise ValueError('A completed verified probe is required')
    report=json.loads((plan.parent/'retrieved/output/planning-step0-complete.json').read_text())
    if report['phase']!='sweetspot' or report['tasks']!=24 or report['split_sha256']!='816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0':raise ValueError('Not the approved twenty-four-task planning probe')
    if thinking and (report['thinking'] is not True or report['tool_output_cap']!=thinking_output_cap or report['final_output_cap']!=thinking_output_cap):
        raise ValueError('Analysis budget does not match the source experiment')
    expected={r['task_id'] for r in report['rows']};root_counts=collections.Counter();branch_counts=collections.Counter();reflection_counts=collections.Counter();cases=[];seen=set();hashes=[]
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    def count_episode(v,counter):
        counter['episodes']+=1;counter['strict_successes']+=int(v['success']);counter['forced_quit']+=int(v['forced_quit']);counter['grade:'+v['grade'].get('failure_type','normal_grade')]+=1
        diagnosis=final_json_diagnosis(v)
        if diagnosis:
            counter['invalid_final_json:'+diagnosis['kind']]+=1
            counter['invalid_final_json_error:'+diagnosis['json_error']]+=1
            counter['invalid_final_json_with_markdown_fence']+=diagnosis['markdown_fence_present']
            counter['invalid_final_json_with_official_plan_tags']+=diagnosis['official_plan_tag_pair']
            counter['invalid_final_json_with_official_day_headers']+=diagnosis['official_day_header_count']>0
            counter['invalid_final_json_with_official_activity_lines']+=diagnosis['official_activity_line_count']>0
        for step in v['steps']:
            n=len(step['token_ids']);counter['steps']+=1;counter['open_thinking']+=not step.get('think_closed',True);counter['parse_error_steps']+=bool(step.get('parse_error'))
            for limit in (thinking_output_cap,) if thinking else (256,1024):counter[f'steps_at_{limit}_token_cap']+=n==limit
            counter['tool_execution_exception_steps']+=any(str(x).startswith('Error during execution:') for x in step.get('execution_results',[]))
            for call,result in zip(step.get('calls',[]),step.get('execution_results',[])):
                if str(result).startswith('Error during execution:'):
                    kind=str(result).split(': ',2)[1];counter['tool_exception:'+call['name']+':'+kind]+=1
                    if call['name']=='filter_by_range' and str(result)=='Error during execution: ValueError: condition_key cannot be found in product data, please check again.':
                        counter['official_filter_missing_attribute_calls']+=1
        if v['steps']:
            n=len(v['steps'][-1]['token_ids']);counter['episodes_ending_at_token_cap']+=n in ((thinking_output_cap,) if thinking else (256,1024))
    for chunk in report['chunks']:
        key=chunk['object_key']
        if '/modern-benchmarks-20261210/' not in key or not chunk['full_oss_readback_verified']:raise ValueError('Archive provenance mismatch')
        stdout=subprocess.run(['/usr/local/bin/ossutil','cat','oss://PROJECT_BUCKET/'+key],check=True,capture_output=True,env=env,timeout=180).stdout
        data,footer=stdout[:chunk['bytes']],stdout[chunk['bytes']:]
        if footer and not re.fullmatch(rb'\s*[0-9]+(?:\.[0-9]+)?\(s\) elapsed\s*',footer):raise ValueError('Unexpected binary CLI framing')
        if len(data)!=chunk['bytes'] or hashlib.sha256(data).hexdigest()!=chunk['sha256']:raise ValueError('OSS CLI archive SHA/size mismatch')
        hashes.append(chunk['sha256'])
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
            for member in archive:
                if not member.isfile():continue
                if member.name.endswith('/repeat0/episode.json'):
                    value=json.load(archive.extractfile(member));identifier=value['task_id']
                    if identifier not in expected or identifier in seen:raise ValueError('Unexpected or duplicate root task')
                    seen.add(identifier);v=value['result'];count_episode(v,root_counts)
                    cases.append({'task_id':identifier,'strict_success':v['success'],'score':v['grade']['score'],'steps':len(v['steps']),
                        'final_json_diagnosis':final_json_diagnosis(v),
                        'tool_execution_exception_steps':sum(any(str(x).startswith('Error during execution:') for x in step.get('execution_results',[])) for step in v['steps']),
                        'terminal_tokens':len(v['steps'][-1]['token_ids']) if v['steps'] else 0,'failure_type':v['grade'].get('failure_type')})
                elif member.name.startswith('reflections/') and member.name.endswith('/branch.json'):
                    v=json.load(archive.extractfile(member))
                    if v['task_id'] not in expected:raise ValueError('Branch outside the approved task cohort')
                    count_episode(v,branch_counts)
                elif member.name.startswith('reflections/') and member.name.endswith('/reflection.json'):
                    v=json.load(archive.extractfile(member));reflection_counts['requests']+=1;reflection_counts['open_thinking']+=not v['think_closed']
                    reflection_counts['at_token_cap']+=len(v['token_ids'])==(thinking_output_cap if thinking else 256)
        del data
    if seen!=expected:raise ValueError('Not all twenty-four cached roots were analyzed')
    return {'status':'complete','source_role':'train_r1','model_size':size,'thinking':thinking,'model_revision':report['model_revision'],
        'execution_code_commit':json.loads(plan.read_text())['spec']['code_commit'],
        'analysis_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'thinking_output_cap':thinking_output_cap if thinking else None,
        'split_sha256':report['split_sha256'],'roots':dict(root_counts),'reflection_requests':dict(reflection_counts),'branches':dict(branch_counts),
        'cases':cases,'verified_archive_sha256':hashes,'raw_local_files_created':0,'new_rollouts':0,'test_tasks_read':0,'paid_API_requests':0}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-size',choices=('8B','14B'),required=True);p.add_argument('--thinking',action='store_true')
    p.add_argument('--thinking-output-cap',type=int,choices=(1536,4096),default=1536);a=p.parse_args();r=analyze(a.model_size,a.thinking,a.thinking_output_cap)
    mode=('-thinking4096' if a.thinking_output_cap==4096 else '-thinking') if a.thinking else '-no-thinking'
    name=a.model_size.lower()+mode+'-failure-types.json';target=ROOT/'evidence/deepplanning'/name;target.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ('model_size','thinking','roots','reflection_requests','branches','raw_local_files_created','new_rollouts')}))
