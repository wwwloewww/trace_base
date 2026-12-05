"""Shared immutable first-user responses, keyed by task and seed, before student acts."""
import fcntl
import hashlib
import json
import re
from pathlib import Path


class FrozenOpening:
    supports_attempt_limits = True

    def __init__(self, provider, directory):
        self.provider, self.model, self.mock = provider, provider.model, provider.mock
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def complete(self, request_id, messages, tools=None, **settings):
        match = re.search(r'-t([^:]+)-s(\d+):user:0$', request_id)
        if match is None:
            return self.provider.complete(request_id, messages, tools, **settings)
        task, seed = match.groups()
        key = hashlib.sha256(f'{task}:{seed}'.encode()).hexdigest()
        fingerprint = hashlib.sha256(json.dumps({'messages': messages, 'tools': tools,
            'settings': settings, 'model': self.model}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = self.directory / (key + '.json')
        with (self.directory / (key + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                record = json.loads(path.read_text())
                if record['fingerprint'] != fingerprint:
                    raise ValueError('frozen opening input differs between arms')
                return record['response']
            response = self.provider.complete(f'd2-opening-t{task}-s{seed}:user:0', messages, tools, **settings)
            message = response['choices'][0]['message']
            if message.get('tool_calls') or not message.get('content', '').strip():
                raise ValueError('invalid opening response')
            pending = path.with_suffix('.pending')
            pending.write_text(json.dumps({'task_id': task, 'seed': int(seed),
                'fingerprint': fingerprint, 'response': response}, ensure_ascii=False, indent=2)+'\n')
            pending.replace(path)
            return response
