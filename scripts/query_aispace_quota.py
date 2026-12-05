"""Read the two authorized Fission quota endpoints with manually imported quota auth."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import urllib.request
import urllib.error

from import_quota_auth import URL, NoRedirect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    auth_file = Path(__file__).resolve().parents[1] / 'work/quota-auth.json'
    try:
        auth = json.loads(auth_file.read_text())
        if auth.get('service') != 'quota' or auth.get('validated_url') != URL:
            raise ValueError('wrong auth scope')
        headers = auth['headers']
        if not isinstance(headers, dict) or not headers.get('Cookie'):
            raise ValueError('missing auth headers')
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        results = {}
        for name, url in [('user', URL), ('groups',
                URL.replace('userQuota.json', 'list.json') + '?currentPage=1&pageSize=100')]:
            with op.open(urllib.request.Request(url, headers=headers), timeout=30) as response:
                payload = json.load(response)
            if not isinstance(payload, dict) or payload.get('success') is not True or payload.get('data') is None:
                raise ValueError('unverified quota response')
            results[name] = payload
        report = {'checked_at': datetime.now(timezone.utc).isoformat(), 'success': True,
            'responses': results,
            'scope': 'raw_quota_response_not_yet_normalized_as_remaining_capacity'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pending = args.output.with_name(args.output.name + '.pending')
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, 'w') as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
        pending.replace(args.output)
        print(json.dumps({'success': True, 'output': str(args.output),
                         'queries_completed': list(results)}))
        return 0
    except urllib.error.HTTPError as error:
        print(json.dumps({'success': False, 'http_status': error.code}))
        return 2 if error.code in (301, 302, 401, 403) else 3
    except Exception as error:
        print(json.dumps({'success': False, 'error_type': type(error).__name__}))
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
