"""Bounded, sanitized connectivity probes using the existing Bailian credential."""
import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--route', choices=['default', 'direct'], required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--kind', choices=['text', 'tool', 'roundtrip'], default='text')
    parser.add_argument('--disable-thinking', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path('/Users/example-user/Documents/agentrsi/idea-new/.local/bailian.json').read_text())
    credential = cfg['credential']
    secret = subprocess.run(['/usr/bin/security', 'find-generic-password', '-s', credential['service'], '-a', credential['account'], '-w'], capture_output=True, text=True)
    if secret.returncode:
        print('AUTH_UNAVAILABLE')
        return 2
    opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if args.route == 'direct' else []), NoRedirect)
    messages = [{'role': 'user', 'content': 'Reply with OK only.' if args.kind == 'text' else 'Call echo with text OK. After the tool returns, reply with its returned text only.'}]
    payload = {'model': args.model, 'messages': messages, 'max_tokens': 512, 'temperature': 0.2}
    if args.disable_thinking:
        payload['enable_thinking'] = False
    if args.kind != 'text':
        payload['tools'] = [{'type': 'function', 'function': {'name': 'echo', 'description': 'Echo text', 'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}}}]
    record = {'time': datetime.now(timezone.utc).isoformat(), 'model': args.model, 'route': args.route, 'kind': args.kind, 'disable_thinking': args.disable_thinking, 'requests': []}
    for turn in range(2 if args.kind == 'roundtrip' else 1):
        started = time.monotonic()
        item = {'turn': turn}
        try:
            request = urllib.request.Request(cfg['base_url'] + '/chat/completions', data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer ' + secret.stdout.strip(), 'Content-Type': 'application/json'})
            with opener.open(request, timeout=45) as response:
                item['http_status'] = response.status
                data = json.load(response)
            choice = data.get('choices', [{}])[0]
            message = choice.get('message', {})
            item.update(status='ok', response_model=data.get('model'), usage=data.get('usage'), finish_reason=choice.get('finish_reason'), content=message.get('content'), tool_calls=message.get('tool_calls', []), request_id=data.get('id'))
            if args.kind == 'text' or (args.kind == 'roundtrip' and turn == 1):
                if (message.get('content') or '').strip() != 'OK' or message.get('tool_calls'):
                    item['status'] = 'invalid_final_response'
            # The probe only sends synthetic OK text. Never log headers or credentials.
            if args.kind in ('tool', 'roundtrip') and turn == 0:
                calls = message.get('tool_calls', [])
                if len(calls) != 1 or calls[0]['function']['name'] != 'echo' or json.loads(calls[0]['function']['arguments']) != {'text': 'OK'}:
                    item['status'] = 'invalid_tool_call'
                    break
                if args.kind == 'roundtrip':
                    messages.append(message)
                    messages.append({'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': 'OK'})
        except urllib.error.HTTPError as exc:
            item.update(status='http_error', http_status=exc.code)
            try:
                err = json.loads(exc.read()).get('error', {})
                item['api_error_code'] = err.get('code')
                item['api_error_type'] = err.get('type')
            except (ValueError, AttributeError):
                pass
            break
        except Exception as exc:
            item.update(status='error', error_type=type(exc).__name__)
            if isinstance(exc, urllib.error.URLError):
                item['reason_type'] = type(exc.reason).__name__
            break
        finally:
            item['elapsed_seconds'] = round(time.monotonic() - started, 3)
            record['requests'].append(item)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(record, ensure_ascii=False))
    return 0 if all(r['status'] == 'ok' for r in record['requests']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
