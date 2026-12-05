"""Assemble verified cache shards into a portable, immutable training dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--require-both-populations',action='store_true')
    p.add_argument('--skill',choices=['A','B'],help='Keep this failure skill and all anchors')
    args=p.parse_args()
    entries={}
    sources={}
    for index in args.index:
        report=json.loads(index.read_text())
        for entry in report['entries']:
            if Path(entry['file']).name != entry['file']:
                raise ValueError('cache filename must be a basename')
            path=index.parent/entry['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
                raise ValueError('cache hash mismatch')
            meta=entry['metadata']
            if meta['split']!='train_demo' or meta['kind'] not in ('failure','anchor'):
                raise ValueError('only verified training populations may be assembled')
            if args.skill and meta['kind']=='failure' and meta['skill']!=args.skill:
                continue
            if meta['supervision']!='full_thinking_and_action_including_EOS':
                raise ValueError('full thinking cache required')
            key=entry['probe_id']
            if key in entries:
                if entries[key]!=entry:
                    raise ValueError('conflicting cache versions for one sample')
                continue
            entries[key]=entry
            sources[key]=path
    if not entries:
        raise ValueError('no completed cache entries')
    kinds={entry['metadata']['kind'] for entry in entries.values()}
    if args.require_both_populations and kinds!={'failure','anchor'}:
        raise ValueError('both failure and anchor caches required')
    args.output.mkdir(parents=True,exist_ok=False)
    names=set()
    for key,entry in sorted(entries.items()):
        if entry['file'] in names:
            raise ValueError('cache filename collision')
        names.add(entry['file'])
        shutil.copyfile(sources[key],args.output/entry['file'])
    ordered=[entry for _,entry in sorted(entries.items())]
    payload={'completed':len(ordered),'entries':ordered,'failure_skill_filter':args.skill,
             'source_indexes':[{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path in args.index]}
    (args.output/'index.json').write_text(json.dumps(payload,indent=2)+'\n')
    counts={kind:sum(e['metadata']['kind']==kind for e in ordered) for kind in ('failure','anchor')}
    print(json.dumps({'entries':len(ordered),'populations':counts,'index':str(args.output/'index.json')}))


if __name__=='__main__':main()
