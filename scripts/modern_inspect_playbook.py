"""Archive the single cached playbook attempt and report format counts, no generation."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--pool-manifest',type=Path,required=True);p.add_argument('--pool-sha256',required=True);a=p.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write,archive_chunk
    from dormant_kv.bfcl_env import visible_reply
    from dormant_kv.benchmark_playbook import whole_rule_playbook
    from transformers import AutoTokenizer
    if not a.pool_manifest.is_relative_to(base) or sha(a.pool_manifest)!=a.pool_sha256:raise ValueError('Frozen pool changed')
    manifest=json.loads(a.pool_manifest.read_text());gatefile=Path(manifest['base_selection']['path'])
    if sha(gatefile)!=manifest['base_selection']['sha256']:raise ValueError('Frozen base changed')
    gate=json.loads(gatefile.read_text());cached=a.pool_manifest.parent/'text-playbook/single-generation.json'
    generated=json.loads(cached.read_text())
    if generated['source_pool_manifest_sha256']!=a.pool_sha256:raise ValueError('Cached generation belongs to another pool')
    tokenizer=AutoTokenizer.from_pretrained(gate['model'],local_files_only=True)
    text=visible_reply(generated['text']);markers=list(re.finditer(r'(?m)^\s*(\d{1,2})[.)]\s+',text));budgets={};rules=[]
    for index,match in enumerate(markers):
        if int(match.group(1))!=len(rules)+1:break
        end=markers[index+1].start() if index+1<len(markers) else len(text)
        body=text[match.end():end].strip()
        if not body:break
        rules.append(body)
    for n in range(10,min(15,len(rules))+1):
        value='\n'.join(f'{i+1}. {rule}' for i,rule in enumerate(rules[:n]))+'\n'
        budgets[str(n)]=len(tokenizer.encode(value,add_special_tokens=False))
    try:_,count,tokens=whole_rule_playbook(text,tokenizer);passed=True;error=None
    except ValueError as exc:passed=False;count=tokens=None;error=str(exc)
    result={'passed':True,'diagnostic_only':True,'playbook_budget_passed':passed,
        'source_pool_manifest_sha256':a.pool_sha256,'source_cache_sha256':sha(cached),'source_cache_bytes':cached.stat().st_size,
        'generation_calls':1,'new_model_rollouts':0,'models_loaded':0,'tokenizer_loaded':True,
        'completion_tokens':len(generated['token_ids']),'think_closed':generated['think_closed'],
        'truncated':generated['truncated'],'visible_tokens':len(tokenizer.encode(text,add_special_tokens=False)),
        'numbered_markers':len(markers),'consecutive_rules':len(rules),'whole_rule_prefix_tokens':budgets,
        'accepted_rules':count,'accepted_tokens':tokens,'format_error':error,
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0}
    result['source_archive']=archive_chunk(cached.parent,[cached],cached.parent/'failed-single-generation.tar.gz',
        json.loads(os.environ['MODERN_PLAYBOOK_DIAGNOSTIC_ARCHIVE']))
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'playbook-format-diagnostic.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='source_archive'}),flush=True)


if __name__=='__main__':main()
