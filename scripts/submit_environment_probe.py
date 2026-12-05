"""Submit one audited CPU-2 environment probe; never replay an uncertain attempt."""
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

from trace_base.oss_transport import ARCHIVE_CONTENT_TYPE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--recover-prompt-receipt', help='Recover outputs of a terminal prompt job without training')
    args = parser.parse_args()
    if not re.fullmatch(r'trace-env-[a-z0-9-]+', args.name):
        raise ValueError('unique trace-env job name required')
    audit = json.loads(Path(args.audit).read_text())
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(audit['checked_at'])).total_seconds()
    if not 0 <= age < 900 or not audit['cpu2_submission_ready']:
        raise ValueError('fresh CPU quota/occupancy audit required')
    receipt = Path(args.receipt)
    if receipt.exists():
        raise ValueError('existing attempt: inspect platform and receipt, never resubmit blindly')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise ValueError('commit and push reviewed code before submission')
    image = json.loads(Path('configs/aispace_preflight.json').read_text())['training_image']['full_registry_reference']
    output = '/jindofs_temp/users/100001/' + args.name
    object_key = 'visual-intelligence/example-namespace/trace-base/environment-probes/' + args.name + '.tgz'
    data = dict(empId='100001', requirementId='89232530', project='default', projectName='volcano',
        jobType='1', modelTaskType=1, taskSource='local', jobName=args.name,
        modelTaskDesc='TRACE isolated uv environment probe; CPU only; bootstrap deadline 900 seconds',
        publicTrainingCodeOssUrl='git@gitlab.example.invalid:shucaizhou/trace_base.git main|' + commit,
        entryFile='scripts/aispace_environment_probe.py', trainingImagePath=image,
        framework='pytorch', region='zhangbei', trainingInputs='[]', inferParams='',
        trainingExtParams=shlex.join(['--output', output]),
        trainingResourceParams=json.dumps(dict(disk='64', instanceCount='1', sharedMemory='8',
            instanceType='CPU-2', extension=json.dumps(dict(profile='0', waiting_for_error='0')))))
    if args.recover_prompt_receipt:
        from run_diagnosis_queue import job_status
        original = json.loads(Path(args.recover_prompt_receipt).read_text())
        if original.get('mode') != 'prompt':
            raise ValueError('prompt training receipt required')
        status = job_status(original)
        if status['jobStatus'] not in {'COMPLETED', 'FAILED', 'CANCELED', 'CANCELLED'}:
            raise ValueError('original training must be terminal before recovery')
        run_name = original['payload_without_capabilities']['jobName']
        if not re.fullmatch(r'trace-prompt-[a-z0-9-]+', run_name):
            raise ValueError('unexpected original run name')
        object_key = 'visual-intelligence/example-namespace/trace-base/prompt-training/' + run_name + '.tgz'
        if original['result_object'] != 'oss://trace-example-bucket/' + object_key:
            raise ValueError('original result destination mismatch')
        data.update(entryFile='scripts/recover_prompt_archive.py',
                    modelTaskDesc='Recover closed prompt training output archive; CPU only; no retraining',
                    trainingExtParams=shlex.join(['--run-name', run_name]))
    plan = {'payload_without_signed_url': dict(data), 'result_object': 'oss://trace-example-bucket/' + object_key,
            'code_commit': commit, 'audit': audit, 'status': 'prepared_not_submitted'}
    if not args.submit:
        print(json.dumps(plan, indent=2))
        return
    import oss2
    credentials = configparser.ConfigParser()
    credentials.read(Path.home() / '.ossutilconfig')
    c = credentials['Credentials']
    bucket = oss2.Bucket(oss2.Auth(c['accesskeyid'], c['accesskeysecret']),
                        'https://oss-cn-zhangjiakou.aliyuncs.com', 'trace-example-bucket')
    signed = bucket.sign_url('PUT', object_key, 3600,
                             headers={'Content-Type': ARCHIVE_CONTENT_TYPE})
    data['trainingExtParams'] += ' --result-put-b64 ' + base64.urlsafe_b64encode(signed.encode()).decode()
    if not args.recover_prompt_receipt:
        uv = json.loads(Path('manifests/uv_linux.json').read_text())
        uv_key = 'visual-intelligence/example-namespace/trace-base/assets/uv/' + uv['sha256'] + '/uv-linux.whl'
        if bucket.head_object(uv_key).content_length != uv['size']:
            raise ValueError('staged uv wheel size mismatch')
        uv_signed = bucket.sign_url('GET', uv_key, 3600)
        data['trainingExtParams'] += ' --uv-wheel-get-b64 ' + base64.urlsafe_b64encode(uv_signed.encode()).decode()
    receipt.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(receipt, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as handle:
        json.dump({**plan, 'status': 'submission_started'}, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    url = 'http://quakestudio.example.invalid/openapi/autoModel/100001/startTrainingJob'
    request = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                    headers={'Content-Type': 'application/x-www-form-urlencoded'})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(request, timeout=60) as response:
            result = json.load(response)
    except Exception as exc:
        print(json.dumps({'status': 'submission_outcome_unknown', 'error_type': type(exc).__name__}))
        return 1
    # Never persist signed upload URLs or echo task parameters.
    data['trainingExtParams'] = shlex.join(['--output', output])
    receipt.write_text(json.dumps({**plan, 'status': 'response_received', 'response': result}, indent=2) + '\n')
    print(json.dumps({k: result.get(k) for k in ('success', 'errorCode', 'errorMessage', 'data')}))
    return 0 if result.get('success') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
