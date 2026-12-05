"""Prepare or submit a single-worker CUDA job with a durable reservation."""
import argparse
import base64
import configparser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import urllib.parse
import urllib.request

from trace_base.cli import load_config
from trace_base.gpu_budget import reserve_job, bind_job
from trace_base.oss_transport import ARCHIVE_CONTENT_TYPE
from trace_base.storage import Store, digest


def validate_audit(audit):
    # Platform enforces permissions and quotas; local records are informational.
    for field in ('gpu_type', 'group', 'region'):
        if not isinstance(audit.get(field), str) or not audit[field].strip():
            raise ValueError('missing GPU submission configuration: ' + field)
    if audit.get('cards') != 1:
        raise ValueError('this entry implements single-GPU execution')


def safe_submission_error(result):
    """Keep actionable platform rejection text without URLs or long capability tokens."""
    if result.get('success') is not False:
        return None
    message = next((result[k] for k in ('errorMsg', 'message', 'msg', 'data')
                    if isinstance(result.get(k), str) and result[k]), '')
    message = re.sub(r'https?://\S+', '[URL removed]', message)
    message = re.sub(r'[A-Za-z0-9_+/=\-]{48,}', '[token removed]', message)
    return message[:2048]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--mode', choices=('training', 'inference', 'hardware', 'student', 'prompt'), default='training')
    parser.add_argument('--training-image', help='Official alternate image for hardware compatibility checks only')
    parser.add_argument('--hardware-runtime', choices=('project', 'platform'), default='project')
    parser.add_argument('--student-runtime', choices=('project', 'ppu'), default='project')
    parser.add_argument('--hardware-model', action='store_true', help='Also probe frozen Qwen3-8B decoding')
    parser.add_argument('--phase', choices=('smoke', 'diagnosis', 'candidates', 'recovery'),
                        help='Use recovery for bounded reruns after failed execution')
    parser.add_argument('--controller-dir', help='New private local directory for student session capabilities')
    parser.add_argument('--candidate-prompt', help='Completed training directory for student validation')
    parser.add_argument('--training-inputs', help='Admitted export from prepare_prompt_training.py')
    parser.add_argument('--training-mode', choices=('overfit', 'train'), default='overfit')
    parser.add_argument('--training-timeout-seconds', type=int, default=28800)
    parser.add_argument('--training-seed', type=int, choices=(17, 29, 43), default=17)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--ledger', default='runs/pilot/state.sqlite')
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--persistent-student', action='store_true')
    args = parser.parse_args()
    if args.persistent_student and args.mode != 'student':
        raise ValueError('persistent mode is for student inference only')
    if args.student_runtime == 'ppu' and (args.mode not in ('student', 'prompt') or not args.training_image):
        raise ValueError('PPU runtime requires a student job and an explicit official image')
    if args.hardware_runtime != 'project' and args.mode != 'hardware':
        raise ValueError('platform runtime is for read-only hardware checks only')
    if args.hardware_model and args.mode != 'hardware':
        raise ValueError('model compatibility probe requires hardware mode')
    if args.training_image and ((args.mode != 'hardware' and not (args.mode in ('student', 'prompt') and args.student_runtime == 'ppu')) or not re.fullmatch(
            r'hub\.docker\.example\.invalid/cro-aispace/quake:[A-Za-z0-9_.-]+', args.training_image)):
        raise ValueError('alternate official image is restricted to hardware checks')
    if not 1 <= args.training_timeout_seconds <= 86400:
        raise ValueError('training timeout must be between 1 and 86400 seconds')
    if args.candidate_prompt and args.mode != 'student':
        raise ValueError('candidate prompt requires student mode')
    if args.mode == 'student' and (not args.controller_dir or Path(args.controller_dir).exists()):
        raise ValueError('student session requires a new controller directory')
    name_pattern = r'trace-prompt-[a-z0-9-]+' if args.mode == 'prompt' else r'trace-capacity-[a-z0-9-]+'
    if not re.fullmatch(name_pattern, args.name):
        raise ValueError('unique job name with mode-specific prefix required')
    receipt = Path(args.receipt)
    if receipt.exists():
        raise ValueError('existing attempt: reconcile; do not resubmit')
    audit = json.loads(Path(args.audit).read_text())
    if args.student_runtime == 'ppu' and audit.get('gpu_type') != 'PPU-ZW810E':
        raise ValueError('PPU inference runtime is validated only for ZW810E')
    validate_audit(audit)
    config = load_config(args.config)
    training_inputs = None
    if args.mode == 'prompt':
        if not args.training_inputs or (args.training_mode == 'overfit' and args.training_seed != 17):
            raise ValueError('admitted training inputs and seed 17 for overfit required')
        from trace_base.training_transport import describe_training_export
        training_inputs = describe_training_export(args.training_inputs, config,
                                                   allow_diagnostic=args.training_mode == 'overfit')
    preflight = json.loads(Path('configs/aispace_preflight.json').read_text())
    if preflight['latest_platform_result'].get('environment_prepared') is not True:
        raise ValueError('successful isolated CPU environment probe required')
    assets = json.loads(Path('manifests/student_assets_oss.json').read_text())
    if (assets.get('status') != 'all_assets_uploaded_and_full_readback_verified'
            or assets.get('model_id') != config['student']['model_id']
            or assets.get('revision') != config['student']['revision']):
        raise ValueError('verified frozen student OSS assets required')
    weights = json.loads(Path('manifests/student_weights.json').read_text())
    candidate = None
    if args.candidate_prompt:
        from trace_base.prompt_artifact import describe_candidate_prompt
        candidate = describe_candidate_prompt(args.candidate_prompt, config, weights)
    token = json.loads(Path('manifests/student_tokenizer.json').read_text())
    official = json.loads(Path('manifests/student_weights_expected.json').read_text())
    if (weights.get('status') != 'all_local_shards_verified_against_official_sha256'
            or weights.get('files') != official.get('files')
            or any(m.get('revision') != assets['revision'] or m.get('model_id') != assets['model_id']
                   for m in (weights, token, official))):
        raise ValueError('official weight and tokenizer identities must agree')
    expected = {n: v['sha256'] for n, v in weights['files'].items()}
    expected.update(token['files'])
    expected['model.safetensors.index.json'] = weights['index_sha256']
    prefix = 'visual-intelligence/example-namespace/trace-base/models/Qwen3-8B/' + assets['revision'] + '/'
    if set(expected) != set(assets['files']):
        raise ValueError('incomplete student asset set')
    for name, entry in assets['files'].items():
        if (entry['sha256'] != expected[name] or entry['object_key'] != prefix + name
                or entry.get('full_readback_verified') is not True):
            raise ValueError('student asset manifest mismatch')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise ValueError('commit and push reviewed code and asset manifests before submission')
    output = '/jindofs_temp/users/100001/' + args.name
    object_key = 'visual-intelligence/example-namespace/trace-base/capacity-probes/' + args.name + '.tgz'
    if args.mode == 'prompt':
        object_key = 'visual-intelligence/example-namespace/trace-base/prompt-training/' + args.name + '.tgz'
    data = dict(empId='100001', requirementId='89232530', project=audit['group'], projectName='volcano',
        jobType='1', modelTaskType=1, taskSource='local', jobName=args.name,
        modelTaskDesc='TRACE CUDA capacity check; one GPU; worker preparation and test deadline 3600 seconds',
        publicTrainingCodeOssUrl='git@gitlab.example.invalid:shucaizhou/trace_base.git main|' + commit,
        entryFile='scripts/aispace_capacity_probe.py', trainingImagePath=args.training_image or preflight['training_image']['full_registry_reference'],
        framework='pytorch', region=audit['region'], trainingInputs='[]', inferParams='',
        trainingExtParams=shlex.join(['--output', output, '--mode', args.mode]),
        trainingResourceParams=json.dumps(dict(disk='100', instanceCount='1', sharedMemory='8',
            instanceType=audit['gpu_type'], extension=json.dumps(dict(profile='0', waiting_for_error='0')))))
    if audit['gpu_type'].startswith('A100'):
        retail_assets = json.loads(Path('manifests/retail_assets_oss.json').read_text())
        data['benchmark'] = ('oss://' + retail_assets['bucket'] + '/'
                             + retail_assets['files']['split_tasks.json']['object_key'])
    phase = args.phase or ('candidates' if args.mode == 'prompt' or candidate else
                           'diagnosis' if args.mode == 'student' else 'smoke')
    if args.mode == 'student':
        data.update(entryFile='scripts/aispace_student_rpc.py',
            modelTaskDesc=('D1 persistent bare student; one model load, isolated sequential episodes' if args.persistent_student else 'TRACE candidate student validation; bounded CUDA mailbox session' if candidate
                          else 'TRACE bare student native diagnosis; bounded CUDA mailbox session'),
            trainingExtParams=shlex.join(['--output', output, '--run-id', args.name, '--config', args.config]))
    if args.mode == 'prompt':
        data.update(entryFile='scripts/aispace_prompt_training.py',
            modelTaskDesc='TRACE admitted soft-prompt ' + args.training_mode + f'; {args.training_timeout_seconds} second worker deadline',
            trainingExtParams=shlex.join(['--output', output, '--config', args.config,
                '--mode', args.training_mode, '--seed', str(args.training_seed), '--timeout-seconds', str(args.training_timeout_seconds)]))
    plan = {'payload_without_capabilities': dict(data), 'code_commit': commit, 'audit': audit,
            'result_object': 'oss://trace-example-bucket/' + object_key,
            'asset_manifest_hash': digest(assets), 'reservation_gpu_seconds': args.training_timeout_seconds if args.mode == 'prompt' else 90000 if args.persistent_student else 7200,
            'ledger': str(Path(args.ledger).resolve()), 'mode': args.mode, 'phase': phase,
            'status': 'prepared_not_submitted'}
    if training_inputs is not None:
        plan['training_inputs'] = training_inputs
        plan['training_mode'] = args.training_mode
        plan['training_seed'] = args.training_seed
    if candidate is not None:
        plan['candidate_prompt'] = candidate
    if not args.submit:
        print(json.dumps(plan, indent=2))
        return 0
    import oss2
    credentials = configparser.ConfigParser()
    credentials.read(Path.home() / '.ossutilconfig')
    c = credentials['Credentials']
    bucket = oss2.Bucket(oss2.Auth(c['accesskeyid'], c['accesskeysecret']),
                        'https://oss-cn-zhangjiakou.aliyuncs.com', 'trace-example-bucket')
    uv = json.loads(Path('manifests/uv_linux.json').read_text())
    uv_key = 'visual-intelligence/example-namespace/trace-base/assets/uv/' + uv['sha256'] + '/uv-linux.whl'
    # Reuse the verified immutable asset manifest. Every worker verifies downloaded
    # bytes against the frozen hashes; repeated HEADs add no integrity guarantee
    # and can stall dispatch on an OSS SDK connection timeout.
    secrets = {'uv_url': bucket.sign_url('GET', uv_key, 604800),
               'asset_urls': {n: bucket.sign_url('GET', e['object_key'], 604800) for n, e in assets['files'].items()},
               'result_url': bucket.sign_url('PUT', object_key, 604800, headers={'Content-Type': ARCHIVE_CONTENT_TYPE})}
    secrets['hardware_runtime'] = args.hardware_runtime
    secrets['hardware_model'] = args.hardware_model
    secrets['student_runtime'] = args.student_runtime
    if candidate is not None:
        from trace_base.student_assets import sha256_file
        descriptor = {'artifact_id': candidate['artifact_id'], 'files': {}}
        prefix = 'visual-intelligence/example-namespace/trace-base/trained-prompts/' + candidate['artifact_id'] + '/'
        for name, row in candidate['files'].items():
            local = Path(args.candidate_prompt) / name
            if sha256_file(local) != row['sha256']:
                raise ValueError('candidate changed before upload')
            bucket.put_object_from_file(prefix + name, str(local))
            if sha256_file(local) != row['sha256']:
                raise ValueError('candidate changed during upload')
            descriptor['files'][name] = {**row, 'url': bucket.sign_url('GET', prefix + name, 604800)}
        secrets['prompt_artifact'] = descriptor
    if training_inputs is not None:
        from trace_base.artifacts import sha256_file
        input_prefix = 'visual-intelligence/example-namespace/trace-base/training-inputs/' + training_inputs['input_id'] + '/'
        descriptor = {'input_id': training_inputs['input_id'], 'files': {}}
        for name, row in training_inputs['files'].items():
            local = Path(args.training_inputs) / name
            if sha256_file(local) != row['sha256']:
                raise ValueError('training export changed before upload')
            key = input_prefix + name
            bucket.put_object_from_file(key, str(local))
            if sha256_file(local) != row['sha256']:
                raise ValueError('training export changed during upload')
            descriptor['files'][name] = {**row, 'url': bucket.sign_url('GET', key, 604800)}
        retail = json.loads(Path('manifests/retail_assets_oss.json').read_text())
        secrets['training_inputs'] = descriptor
        secrets['retail_urls'] = {name: bucket.sign_url('GET', row['object_key'], 604800)
                                 for name, row in retail['files'].items()}
    if args.mode == 'student':
        from trace_base.tokenization import load_student_tokenizer
        import hashlib
        tokenizer = load_student_tokenizer('work/student/Qwen3-8B', 'manifests/student_tokenizer.json')
        identity = {'model_id': config['student']['model_id'], 'revision': config['student']['revision'],
            'weight_manifest_hash': digest(weights), 'module_ids': [], 'use_prompt': False,
            'prompt_sha256': None, 'template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            'decoding': 'greedy', 'max_new_tokens': 1024,
            'max_context': config['student'].get('max_context', 8192)}
        from trace_base.student_protocol import inference_identity
        identity.update(inference_identity(config))
        if candidate is not None:
            identity.update(module_ids=[candidate['artifact_id']], use_prompt=True,
                            prompt_sha256=candidate['tensor_sha256'])
        root = 'visual-intelligence/example-namespace/trace-base/student-rpc/' + args.name + '/'
        def signed(direction, method):
            headers = {'Content-Type': ARCHIVE_CONTENT_TYPE} if method == 'PUT' else None
            if args.persistent_student:
                return [bucket.sign_url(method, root + direction + '/current.json', 604800, headers=headers)]
            return [bucket.sign_url(method, root + direction + '/' + f'{i:03d}.json', 604800,
                                    headers=headers) for i in range(41)]
        if args.persistent_student:
            secrets['persistent'] = True
        secrets['mailbox'] = {'request_get': signed('request', 'GET'), 'response_put': signed('response', 'PUT')}
        secrets['ready_url'] = bucket.sign_url('PUT', root + 'ready.json', 604800,
                                              headers={'Content-Type': ARCHIVE_CONTENT_TYPE})
        controller = Path(args.controller_dir)
        controller.mkdir(mode=0o700, parents=True, exist_ok=False)
        local = {'mailbox.json': json.dumps({'request_put': signed('request', 'PUT'),
                                            'response_get': signed('response', 'GET')}),
                 'ready-url.txt': bucket.sign_url('GET', root + 'ready.json', 604800),
                 'student-identity.json': json.dumps(identity, indent=2)}
        for name, content in local.items():
            with os.fdopen(os.open(controller / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as handle:
                handle.write(content)
    data['trainingExtParams'] += ' --capabilities-b64 ' + base64.urlsafe_b64encode(json.dumps(secrets).encode()).decode()
    store = Store(args.ledger, config, mock=False)
    reserve_job(store, args.name, phase=phase, cards=1, allocation_seconds=args.training_timeout_seconds if args.mode == 'prompt' else 90000 if args.persistent_student else 7200,
                code_commit=commit, gpu_type=audit['gpu_type'])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(receipt, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as handle:
        json.dump({**plan, 'status': 'submission_started'}, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    request = urllib.request.Request('http://quakestudio.example.invalid/openapi/autoModel/100001/startTrainingJob',
        data=urllib.parse.urlencode(data).encode(), headers={'Content-Type': 'application/x-www-form-urlencoded'})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(request, timeout=60) as response:
            result = json.load(response)
        # Persist only the documented status URL; never echo a returned payload.
        parsed = urllib.parse.urlsplit(result.get('data', '') if isinstance(result.get('data'), str) else '')
        if (result.get('success') is not True or parsed.scheme != 'https'
                or parsed.netloc != 'quakestudio.example.invalid'
                or parsed.path != '/openapi/autoModel/getTrainingJobInfo' or parsed.fragment):
            failure = {'success': result.get('success'),
                       'error_code': str(result.get('errorCode', result.get('code', '')))[:80],
                       'data_type': type(result.get('data')).__name__,
                       'message': safe_submission_error(result)}
            receipt.write_text(json.dumps({**plan, 'status': 'submission_response_unrecognized',
                                          'response_summary': failure}, indent=2) + '\n')
            print(json.dumps(failure))
            raise ValueError('submission response requires reconciliation')
        query = urllib.parse.parse_qs(parsed.query, strict_parsing=True)
        if (set(query) != {'empId', 'projectName', 'modelTrainingJobId'}
                or query['empId'] != ['100001'] or query['projectName'] != ['volcano']
                or len(query['modelTrainingJobId']) != 1 or not query['modelTrainingJobId'][0].isdigit()):
            raise ValueError('unexpected status receipt')
        job_id = int(query['modelTrainingJobId'][0])
        safe = {'success': True, 'data': result['data']}
        receipt.write_text(json.dumps({**plan, 'status': 'submitted', 'response': safe}, indent=2) + '\n')
        bind_job(store, args.name, training_job_id=job_id)
        print(json.dumps({'status': 'submitted', 'training_job_id': job_id}))
        return 0
    except Exception as exc:
        print(json.dumps({'status': 'submission_requires_reconciliation', 'error_type': type(exc).__name__}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
