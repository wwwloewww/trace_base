"""Repack a closed prompt-training output without loading or retraining a model."""
import argparse
import base64
import json
from pathlib import Path
import re
import sys
import tempfile
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trace_base.artifacts import pack_outputs
from trace_base.oss_transport import archive_put_request
from trace_base.providers import NoRedirect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--result-put-b64', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'trace-prompt-[a-z0-9-]+', args.run_name):
        raise ValueError('invalid training run')
    source = Path('/jindofs_temp/users/100001') / args.run_name
    report = json.loads((source / 'report.json').read_text())
    if not isinstance(report.get('worker', {}).get('returncode'), int):
        raise ValueError('closed worker report required')
    url = base64.urlsafe_b64decode(args.result_put_b64).decode()
    parsed = urllib.parse.urlsplit(url)
    expected = '/visual-intelligence/example-namespace/trace-base/prompt-training/' + args.run_name + '.tgz'
    if (parsed.scheme != 'https' or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
            or urllib.parse.unquote(parsed.path) != expected or parsed.fragment):
        raise ValueError('unexpected recovery destination')
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / 'result.tgz'
        receipt = pack_outputs(source, archive)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(archive_put_request(url, archive.read_bytes()), timeout=60) as response:
            if response.status != 200:
                raise ValueError('recovery upload failed')
        print(json.dumps({'archive_uploaded': True, 'archive_sha256': receipt['archive_sha256'],
                          'scope': 'archive_recovery_not_training_success'}))


if __name__ == '__main__':
    main()
