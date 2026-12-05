"""Recoverable Qwen4-Max xhigh checks for newly generated bare anchor actions."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys

from trace_base.cli import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('runs/diag-d5/anchors-8b-elastic-v1'))
    p.add_argument('--concurrency', type=int, default=16)
    args = p.parse_args()
    root = args.root
    base_url = load_config('configs/diag-d5-rollout.toml')['api']['base_url']

    def run(request):
        folder = request.parent
        response = folder/'response.json'
        if not response.exists():
            subprocess.run([sys.executable, str(Path.home()/'.codex/skills/bailian-api/scripts/call_bailian.py'),
                '--base-url', base_url, '--model', 'qwen4-max', '--effort', 'xhigh',
                '--messages', str(request), '--output', str(response),
                '--keychain-service', 'agentrsi.idea_1.bailian', '--keychain-account', 'zhanghangrui',
                '--timeout', '1800'], capture_output=True, text=True, check=True)
        raw = json.loads(response.read_text())
        choice = raw['choices'][0]
        if choice['finish_reason'] != 'stop':
            raise ValueError('incomplete judge response')
        text = choice['message']['content'].strip()
        if text.startswith('```'):
            text = '\n'.join(text.splitlines()[1:-1])
        v = json.loads(text)
        if any(type(v.get(k)) is not bool for k in ('action_valid', 'uncertain')):
            raise ValueError('invalid judge booleans')
        if not isinstance(v.get('reason'), str) or not v['reason'].strip() or not isinstance(v.get('evidence'), list) or not v['evidence']:
            raise ValueError('missing judgment evidence')
        v.update(accepted=v['action_valid'] and not v['uncertain'], probe_id=folder.name,
                 model=raw['model'], usage=raw.get('usage'))
        (folder/'verdict.json').write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n')

    requests = sorted((root/'judgments').glob('*/messages.json'))
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(run, request): request.parent.name for request in requests}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append({'probe_id': futures[future], 'error_type': type(exc).__name__})
    verdicts = [json.loads(p.read_text()) for p in (root/'judgments').glob('*/verdict.json')]
    expected = len((root/'inputs.jsonl').read_text().splitlines())
    failed = len(list((root/'judgments').glob('*/generation_failure.json')))
    summary = {'expected': expected, 'judged': len(verdicts), 'accepted': sum(v['accepted'] for v in verdicts),
               'generation_failed': failed, 'complete': len(verdicts)+failed == expected, 'errors': errors}
    (root/'judgment_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
