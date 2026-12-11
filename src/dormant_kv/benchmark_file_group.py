"""Small-adapter synchronous all-reduce through shared project storage.

Each physical worker handles disjoint logical ranks. Persist gradients before
barriers; no model/data sampling or extra optimizer updates occur here.
"""
import hashlib,json,time
from pathlib import Path


class LogicalFileGroup:
    def __init__(self,root,rank,world=4,timeout=900):
        if world!=4 or not 0<=rank<world:raise ValueError('Only fixed four-worker layout supported')
        self.root=Path(root);self.rank=rank;self.world=world;self.timeout=timeout
        self.root.mkdir(parents=True,exist_ok=True)

    def _write(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        for _ in range(61):
            try:
                if path.read_bytes()==data:return
            except FileNotFoundError:pass
            time.sleep(.5)
        raise OSError('Shared write did not become visible')

    def _gather(self,label,value):
        directory=self.root/label;directory.mkdir(parents=True,exist_ok=True)
        own=directory/f'rank{self.rank}.json'
        self._write(own,json.dumps({'rank':self.rank,'world':self.world,'value':value},allow_nan=False).encode())
        deadline=time.monotonic()+self.timeout;rows=[]
        for rank in range(self.world):
            file=directory/f'rank{rank}.json'
            while True:
                try:record=json.loads(file.read_bytes())
                except (FileNotFoundError,json.JSONDecodeError):
                    if time.monotonic()>deadline:raise TimeoutError('Shared logical-rank barrier timed out')
                    time.sleep(.5);continue
                if record['rank']!=rank or record['world']!=self.world:raise ValueError('Wrong physical rank receipt')
                rows.append(record['value']);break
        return rows

    def average_gradients(self,parameters,logical_count,step):
        import torch
        from safetensors.torch import save,load
        if logical_count<=0:raise ValueError('Empty global batch')
        sizes=[p.numel()for p in parameters]
        flat=torch.cat([(torch.zeros_like(p)if p.grad is None else p.grad).detach().float().cpu().reshape(-1)for p in parameters])
        data=save({'gradient':flat});file=self.root/f'grad-{step:03d}-rank{self.rank}.safetensors'
        self._write(file,data)
        rows=self._gather(f'grad-{step:03d}',{'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'sizes':sizes,'logical_count':logical_count})
        total=None
        for rank,row in enumerate(rows):
            if row['sizes']!=sizes or row['logical_count']!=logical_count:raise ValueError('Logical gradient layout differs')
            path=self.root/f'grad-{step:03d}-rank{rank}.safetensors';deadline=time.monotonic()+self.timeout
            while True:
                try:raw=path.read_bytes()
                except FileNotFoundError:raw=b''
                if len(raw)==row['bytes']and hashlib.sha256(raw).hexdigest()==row['sha256']:break
                if time.monotonic()>deadline:raise TimeoutError('Shared gradient bytes unavailable')
                time.sleep(.5)
            tensor=load(raw)['gradient']
            if tensor.dtype!=torch.float32 or tensor.numel()!=sum(sizes)or not torch.isfinite(tensor).all():raise ValueError('Invalid shared gradient')
            if total is None:total=tensor.clone()
            else:total.add_(tensor)
        total.div_(logical_count);offset=0
        for p,size in zip(parameters,sizes):
            if p.grad is None:p.grad=torch.zeros_like(p)
            p.grad.copy_(total[offset:offset+size].view_as(p).to(p.device,p.dtype));offset+=size

    def metrics(self,losses,diagnostics,step):
        parts=self._gather(f'metrics-{step:03d}',{'losses':losses,'diagnostics':diagnostics})
        result={};diags=[]
        for part in parts:
            for stream,values in part['losses'].items():result.setdefault(stream,[]).extend(values)
            diags+=part['diagnostics']
        return result,diags
