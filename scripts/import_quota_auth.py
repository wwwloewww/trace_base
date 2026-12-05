"""Validate user-copied read-only quota cURL; never execute cURL or inspect a browser."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import urllib.request
import urllib.error
import urllib.parse

URL = 'https://mapps.example.invalid/proxy/fission/api/trainingquota/userQuota.json'


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def parse(raw):
    try:
        args = shlex.split(raw.replace('\\\n', ' '))
    except ValueError:
        raise ValueError('INVALID_CURL') from None
    urls = [x for x in args if x.startswith(('http://', 'https://'))]
    if not args or args[0] != 'curl' or len(urls) != 1:
        raise ValueError('EXPECTED_ONE_CURL_REQUEST')
    u = urllib.parse.urlsplit(urls[0])
    if urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, '', '')) != URL or u.fragment:
        raise ValueError('COPY_QUOTA_USER_REQUEST')
    headers = {}
    cookies = []
    for i, arg in enumerate(args[:-1]):
        value = args[i + 1]
        if arg in ('-X', '--request') and value.upper() != 'GET':
            raise ValueError('GET_ONLY')
        if arg in ('-b', '--cookie'):
            cookies.append(value)
        if arg in ('-H', '--header'):
            name, sep, content = value.partition(':')
            name, content = name.lower().strip(), content.strip()
            if sep and name == 'cookie':
                cookies.append(content)
            elif sep and (name in {'accept', 'origin', 'referer', 'user-agent', 'authorization', 'csrftoken'} or name.startswith('x-')):
                headers[name] = content
    if len(cookies) != 1 or not cookies[0] or '=' not in cookies[0]:
        raise ValueError('EXPECTED_ONE_COOKIE_HEADER')
    headers['Cookie'] = cookies[0]
    if any('\r' in v or '\n' in v for v in headers.values()):
        raise ValueError('INVALID_HEADER')
    return headers


def main():
    try:
        raw = subprocess.run(['pbpaste'], capture_output=True, text=True, check=True, timeout=5).stdout
        headers = parse(raw)
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        with op.open(urllib.request.Request(URL, headers=headers), timeout=30) as response:
            payload = json.load(response)
        if not isinstance(payload, dict) or payload.get('success') is not True or payload.get('data') is None:
            raise ValueError('QUOTA_RESPONSE_NOT_VERIFIED')
        destination = Path(__file__).resolve().parents[1] / 'work/quota-auth.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_suffix('.pending')
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, 'w') as output:
            json.dump({'service': 'quota', 'headers': headers, 'validated_url': URL}, output)
        pending.replace(destination)
        print('QUOTA_AUTH_VERIFIED_AND_SAVED')
        return 0
    except Exception as error:
        # Never echo clipboard, response bodies, URLs with parameters or credentials.
        print('QUOTA_IMPORT_FAILED: ' + type(error).__name__)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
