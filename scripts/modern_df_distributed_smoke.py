"""Four retained-H20 smoke for shared-storage logical-gradient reduction."""
import argparse,json,os,time,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);p.add_argument('--rank',type=int,required=True)
    p.add_argument('--communication',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.code_root/'src'))
    import torch
    from dormant_kv.benchmark_file_group import LogicalFileGroup
    start=time.monotonic();group=LogicalFileGroup(a.communication,a.rank,timeout=300);errors=[]
    for step,active in enumerate([list(range(8)),[0,1,4,5]],1):
        w=torch.tensor([.1,.2,.3],device='cuda',requires_grad=True)
        for logical in active:
            if logical%4==a.rank:(w*(logical+1)).square().mean().backward()
        group.average_gradients([w],len(active),step)
        reference=torch.tensor([.1,.2,.3],requires_grad=True)
        sum((reference*(logical+1)).square().mean()for logical in active).div(len(active)).backward()
        error=float((w.grad.cpu()-reference.grad).abs().max());errors.append(error)
        if not torch.allclose(w.grad.cpu(),reference.grad,rtol=1e-6,atol=1e-6):raise ValueError('Logical gradient averaging changed')
    report={'passed':True,'world_size':4,'rank':a.rank,'backend':'shared_storage_fp32_gradient_sum','GPU':torch.cuda.get_device_name(0),
            'logical_batches_checked':[8,4],'gradient_max_abs_errors':errors,'seconds':time.monotonic()-start}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'distributed-smoke.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
