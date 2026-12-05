"""Read this project's existing AISpace demand; never creates or changes a demand."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    # Reuse the installed workflow's credential parser, without browser fallback.
    sys.path.insert(0, str(Path.home() / '.codex/skills/agentrsi-workflow/scripts'))
    from fetch_logs import load_cookie, NoRedirect, classify, FetchError
    endpoint = 'https://aispace.example.invalid/api/modelRequirement/findById?requirementId=11021'
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        request = urllib.request.Request(endpoint, headers={
            'Cookie': load_cookie(Path.home() / '.aispace-fetcher/cookies.json'),
            'Accept': 'application/json', 'Referer': 'https://aispace.example.invalid/'})
        with opener.open(request, timeout=30) as response:
            payload = json.loads(classify(response.status,
                response.headers.get('Content-Type', ''), response.read()))
        data = payload['data']
        if payload.get('success') is not True or data['id'] != 11021 or data['aoneId'] != 89232530:
            raise ValueError('demand identity mismatch')
        status = data['requirementStatus']
        if not isinstance(status, str) or not status:
            raise ValueError('missing demand status')
        result = {'checked_at': datetime.now(timezone.utc).isoformat(),
            'source': endpoint, 'success': True, 'internal_id': data['id'],
            'demand_id': data['aoneId'], 'name': data['requirementName'],
            'status': status, 'scope': 'demand_identity_and_status_only_not_gpu_quota'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pending = args.output.with_name(args.output.name + '.pending')
        pending.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        pending.replace(args.output)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except FetchError as error:
        print(json.dumps({'success': False, 'error': error.status}))
        return error.code
    except urllib.error.HTTPError as error:
        print(json.dumps({'success': False, 'http_status': error.code}))
        return 2 if error.code in (301, 302, 401, 403) else 3
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({'success': False, 'error_type': type(error).__name__}))
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
