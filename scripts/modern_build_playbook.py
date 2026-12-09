"""Generate the one frozen Text Playbook from the admitted R1 pool only."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--prerequisites',type=Path,required=True);p.add_argument('--pool-manifest',type=Path,required=True)
    p.add_argument('--pool-sha256',required=True);a=p.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write,archive_chunk
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.benchmark_playbook import privileged_difference,whole_rule_playbook
    from dormant_kv.bfcl_env import visible_reply
    from dormant_kv.benchmark_data import freeze_manifest
    gate=json.loads(a.prerequisites.read_text());manifest=json.loads(a.pool_manifest.read_text())
    if not a.pool_manifest.is_relative_to(base) or not a.prerequisites.is_relative_to(base):raise ValueError('Playbook paths escaped project Jindo disk')
    if (gate.get('passed') is not True or sha(a.pool_manifest)!=a.pool_sha256 or manifest['base_selection_sha256']!=sha(a.prerequisites)
            or manifest['round']!=1 or manifest.get('all_requested_passes_complete') is not True):
        raise PermissionError('Playbook requires a frozen admitted R1 pool')
    pool=manifest['pools']['wake_r1'];file=Path(pool['path'])
    if not file.is_relative_to(base) or sha(file)!=pool['sha256']:raise ValueError('Frozen wake pool changed')
    rows=[json.loads(line) for line in file.read_text().splitlines() if line]
    if len(rows)!=pool['rows'] or any(r['source_split']!='train_r1' or not r['strict_branch_success'] for r in rows):
        raise ValueError('Invalid playbook training provenance')
    directory=a.pool_manifest.parent/'text-playbook';directory.mkdir(exist_ok=True)
    import torch
    torch.set_num_threads(2);policy=LocalBenchmarkPolicy(gate['model'],thinking=gate['thinking'])
    examples=[];seen=set()
    for row in rows:
        privilege=privileged_difference(row['student_prompt'],row['teacher_prompt'])
        action=visible_reply(policy.tokenizer.decode(row['completion_ids'],skip_special_tokens=False))
        key=(privilege,action)
        if key in seen:continue
        seen.add(key);examples.append({'corrective_strategy':privilege,'successful_action':action})
    messages=[{'role':'system','content':'Distill exactly 12 generally useful tool-use or planning rules from these verified training corrections. '
        'Use only their evidence. Write 400–600 tokens in total, approximately 35–45 tokens per rule. '
        'Use numbered lines 1. through 12. with no preamble. Avoid scenario-specific identifiers or memorized answers.'},
        {'role':'user','content':json.dumps(examples,ensure_ascii=False)}]
    cached=directory/'single-generation.json'
    if cached.exists():generated=json.loads(cached.read_text())
    else:
        generated=policy.generate(messages,None,seed=17,max_new_tokens=1536 if gate['thinking'] else 768)
        generated.update(source_pool_manifest_sha256=a.pool_sha256,
                         prompt_tokens=len(policy.encode(messages).input_ids[0]))
        write(cached,generated)
    if generated['source_pool_manifest_sha256']!=a.pool_sha256:raise ValueError('Playbook generation cache belongs to a different pool')
    value,count,tokens=whole_rule_playbook(visible_reply(generated['text']),policy.tokenizer)
    dest=directory/'playbook.txt';data=value.encode()
    if dest.exists():
        if dest.read_bytes()!=data:raise ValueError('Refusing to alter frozen playbook')
    else:
        with dest.open('xb') as stream:stream.write(data)
    dest.chmod(0o444)
    summary={'passed':True,'group':'Text Playbook','kind':'playbook','path':str(dest),'sha256':sha(dest),
        'rule_count':count,'token_count':tokens,'source_pool_manifest_sha256':a.pool_sha256,
        'wake_rows':len(rows),'unique_correction_pairs':len(examples),'generation_calls':1,'seed':17,
        'input_tokens':generated['prompt_tokens'],'input_truncation_applied':False,
        'generation_thinking':gate['thinking'],
        'dev_tasks_read':0,'test_tasks_read':0,'paid_API_requests':0}
    freeze_manifest(directory/'playbook-manifest.json',summary)
    receipt=archive_chunk(directory,[dest,cached,directory/'playbook-manifest.json'],directory/'playbook.tar.gz',
                          json.loads(os.environ['MODERN_PLAYBOOK_ARCHIVE']))
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'playbook-complete.json',{**summary,'archive':receipt})


if __name__=='__main__':main()
