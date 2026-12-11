"""Merge four disjoint logical draw logs; only identical final weights accepted."""
import argparse,json,os,sys,shutil
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--rank-archives',action='store_true');a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_training import logical_batches
    from modern_collect_bfcl import sha,write,archive_chunk
    root=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/bfcl-thinking-action-focused-v1/training/m1-world4-recovery-v3')
    spec=json.loads(os.environ['MODERN_DF_WORLD4_FINAL']);reports=spec['rank_reports'];draws=[];fingerprints=[]
    if len(reports)!=4:raise ValueError('Four final rank receipts required')
    for rank,report in enumerate(reports):
        directory=root/f'rank{rank}';complete=json.loads((directory/'completed.json').read_text());config=json.loads((directory/'training.json').read_text())
        if (report['updates']!=46 or report['physical_world_size']!=4 or not report['archive']['full_oss_readback_verified']
                or report['checkpoint_sha256']!=sha(directory/'final.safetensors')or complete['checkpoint_sha256']!=report['checkpoint_sha256']
                or config['physical_world_size']!=4 or config['logical_global_batch']!=8):raise ValueError('Rank final receipt differs')
        fingerprints.append(report['checkpoint_sha256'])
        rows=[json.loads(l)for l in(directory/'draws.jsonl').read_text().splitlines()if l]
        if any(r['logical_rank']%4!=rank for r in rows):raise ValueError('Draw executed by wrong physical rank')
        draws+=rows
    if len(set(fingerprints))!=1:raise ValueError('Four ranks did not finish with identical final weights')
    draws.sort(key=lambda r:(r['step'],r['logical_rank']))
    expected=[(step,rank,stream,index,17+step*8+rank)for step,batch in enumerate(logical_batches('m1',91,epochs=2),1)for rank,stream,index in batch]
    if [(r['step'],r['logical_rank'],r['stream'],r['row_index'],r['seed'])for r in draws]!=expected:raise ValueError('Logical schedule changed')
    if a.rank_archives:
        summary=json.loads((root/'completed.json').read_text())
        final=root/'final.safetensors'
        if (summary['checkpoint']!=str(final) or summary['checkpoint_sha256']!=fingerprints[0]
                or sha(final)!=fingerprints[0] or not summary['four_rank_final_weights_identical']
                or [json.loads(line)for line in (root/'draws.jsonl').read_text().splitlines()]!=draws
                or any(sha(root/name)!=sha(root/'rank0'/name) for name in ('steps.jsonl','optimizer.pt'))):
            raise ValueError('Merged checkpoint or logical draw record differs from the four rank archives')
        names=('final.safetensors','optimizer.pt','steps.jsonl','training.json','draws.jsonl','completed.json')
        receipt=archive_chunk(root,[root/name for name in names],root/'merged-final-training.tar.gz',spec['archive'])
        write(Path(os.environ['TRACE_JOB_OUTPUT'])/'training-complete.json',{**summary,'archive':receipt,
            'rank_archives':[r['archive'] for r in reports],'physical_world_size':4,'logical_batch':8})
        return
    for name in ['final.safetensors','optimizer.pt','steps.jsonl']:shutil.copyfile(root/'rank0'/name,root/name)
    config=json.loads((root/'rank0/training.json').read_text());config['output']=str(root)
    config['distribution']='4 physical GPUs, disjoint logical_rank modulo4; FP32 shared-storage sum / actual logical batch; one clip and optimizer update'
    write(root/'training.json',config);(root/'draws.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in draws))
    summary=json.loads((root/'rank0/completed.json').read_text());summary.update(checkpoint=str(root/'final.safetensors'),four_rank_final_weights_identical=True)
    write(root/'completed.json',summary)
    superseded=root.parent/'m1-clean9-recovery-v2'
    old_files=[p for p in superseded.rglob('*')if p.is_file()]
    archived=archive_chunk(superseded,old_files,root/'superseded-partial.tar.gz',spec['superseded_archive'])
    write(root/'superseded-single-card-archive.json',{'archive':archived,'reason':'User requested all available cards; superseded by matched four-card training','model_failure':False})
    files=[p for p in root.rglob('*')if p.is_file()];receipt=archive_chunk(root,files,root/'all-ranks-training.tar.gz',spec['archive'])
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'training-complete.json',{**summary,'archive':receipt,'physical_world_size':4,'logical_batch':8})

if __name__=='__main__':main()
