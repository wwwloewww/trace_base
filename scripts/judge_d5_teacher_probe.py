"""Run recoverable Qwen4-Max xhigh judgments and apply the frozen 20-case gate."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
from trace_base.cli import load_config


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path('runs/diag-d5/teacher-probe-v2'));parser.add_argument('--probe-id',action='append');args=parser.parse_args();root=args.root
    inputs=[json.loads(line) for line in (root/'inputs.jsonl').read_text().splitlines()]
    teacher=json.loads((root/'manifest.json').read_text()).get('teacher','Qwen/Qwen3-8B')
    api=load_config('configs/diag-d5-rollout.toml')['api']['base_url']
    def run(row):
        folder=root/'judgments'/row['probe_id'];request=folder/'messages.json';response=folder/'response.json'
        if (folder/'verdict.json').exists():return
        if not request.exists():return
        if not response.exists():
            command=[sys.executable,str(Path.home()/'.codex/skills/bailian-api/scripts/call_bailian.py'),'--base-url',api,'--model','qwen4-max','--effort','xhigh','--messages',str(request),'--output',str(response),'--keychain-service','agentrsi.idea_1.bailian','--keychain-account','zhanghangrui','--timeout','1800']
            subprocess.run(command,capture_output=True,text=True,check=True)
        raw=json.loads(response.read_text());choice=raw['choices'][0]
        assert choice['finish_reason']=='stop'
        text=choice['message']['content'].strip()
        if text.startswith('```'):text='\n'.join(text.splitlines()[1:-1])
        verdict=json.loads(text)
        for field in ('correction_effective','action_valid','meta_leak','uncertain'):
            if type(verdict.get(field)) is not bool:raise ValueError('invalid judgment boolean')
        if not isinstance(verdict.get('reason'),str) or not verdict['reason'].strip():raise ValueError('missing judgment reason')
        if not isinstance(verdict.get('evidence'),list) or not verdict['evidence']:raise ValueError('missing evidence')
        verdict.update(probe_id=row['probe_id'],skill=row['skill'],model=raw['model'],usage=raw.get('usage'))
        verdict['accepted']=verdict['correction_effective'] and verdict['action_valid'] and not verdict['meta_leak'] and not verdict['uncertain']
        (folder/'verdict.json').write_text(json.dumps(verdict,ensure_ascii=False,indent=2)+'\n')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        selected=[row for row in inputs if not args.probe_id or row['probe_id'] in set(args.probe_id)]
        if args.probe_id and len(selected)!=len(set(args.probe_id)):raise ValueError('unknown probe ID')
        futures={pool.submit(run,row):row['probe_id'] for row in selected}
        for future in concurrent.futures.as_completed(futures):
            try:future.result()
            except Exception as exc:print(json.dumps({'probe_id':futures[future],'error_type':type(exc).__name__}),flush=True)
    counts={k:{'accepted':0,'judged':0,'generation_failed':0,'uncertain':0,'meta_leak':0} for k in ('A','B')}
    for row in inputs:
        folder=root/'judgments'/row['probe_id'];c=counts[row['skill']]
        if (folder/'verdict.json').exists():
            v=json.loads((folder/'verdict.json').read_text());c['judged']+=1
            for k in ('accepted','uncertain','meta_leak'):c[k]+=int(v[k])
        elif (folder/'generation_failure.json').exists():c['generation_failed']+=1
    denominator=len(inputs)
    complete=sum(c['judged']+c['generation_failed'] for c in counts.values())==denominator
    accepted=sum(c['accepted'] for c in counts.values());fraction=accepted/denominator
    decision='pending'
    if complete:
        if teacher=='Qwen/Qwen3-32B':
            # The 80%/60% thresholds select whether to keep 8B or upgrade.
            # No aggregate 32B acceptance threshold was specified. Every
            # individual target still requires a valid, leak-free correction.
            decision='generate_32b_candidates_with_individual_verification'
        elif fraction>=0.8:decision='proceed_8b_cache'
        elif fraction<0.6:decision='upgrade_32b'
        else:decision='review_intermediate'
    summary={'teacher':teacher,'complete':complete,'skills':counts,'accepted':accepted,'denominator':denominator,'fraction':fraction,'decision':decision}
    (root/'judgment_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
