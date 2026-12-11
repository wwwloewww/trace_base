from concurrent.futures import ThreadPoolExecutor

import torch

from dormant_kv.benchmark_file_group import LogicalFileGroup


def test_four_workers_match_serial_full_and_short_final_batch(tmp_path):
    def worker(rank):
        group=LogicalFileGroup(tmp_path,rank,timeout=10);results=[]
        for step,active in enumerate([list(range(8)),[0,1,4,5]],1):
            weight=torch.tensor([.1,.2,.3],requires_grad=True)
            for logical in active:
                if logical%4==rank:(weight*(logical+1)).square().mean().backward()
            group.average_gradients([weight],len(active),step)
            results.append(weight.grad.clone())
        return results
    with ThreadPoolExecutor(max_workers=4)as executor:results=list(executor.map(worker,range(4)))
    for step,active in enumerate([list(range(8)),[0,1,4,5]]):
        reference=torch.tensor([.1,.2,.3],requires_grad=True)
        sum((reference*(logical+1)).square().mean()for logical in active).div(len(active)).backward()
        for rank in range(4):
            torch.testing.assert_close(results[rank][step],reference.grad,rtol=1e-6,atol=1e-6)
            assert torch.equal(results[rank][step],results[0][step])
