"""Observability/own-child cleanup adapter; no model, task or scoring changes."""
import argparse,json,os,runpy,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a,rest=p.parse_known_args()
    from loguru import logger
    logger.disable('tau2')  # Raw events go to the private journal, never control stdout.
    namespace=runpy.run_path(str(a.source),run_name='tau2_frozen_core')
    cls=namespace['Models'];initialize=cls.__init__;generate=cls.generate
    def init(self,*args,**kwargs):
        print(json.dumps({'local_model_pair_loading':True}),flush=True)
        try:initialize(self,*args,**kwargs)
        except BaseException:
            process=getattr(self,'process',None)
            if process is not None and process.poll()is None:
                process.terminate()
                try:process.wait(timeout=30)
                except Exception:process.kill();process.wait(timeout=30)
            raise
        print(json.dumps({'local_model_pair_ready':True,'models':self.ready}),flush=True)
    def observed(self,*args,**kwargs):
        started=time.monotonic();result=generate(self,*args,**kwargs)
        path=Path(json.loads(os.environ['TAU2_LOCAL_SPEC'])['output'])/'model-generations.jsonl'
        # Each append is closed so an interrupted episode remains recoverable.
        with path.open('a')as stream:stream.write(json.dumps({'arguments':args,'keywords':kwargs,'result':result},ensure_ascii=False)+'\n')
        print(json.dumps({'generation_role':result['role'],'model':result['model'],'tokens':len(result['token_ids']),
            'seconds':round(time.monotonic()-started,3),'think_closed':result['think_closed'],'truncated':result['truncated']}),flush=True)
        return result
    cls.__init__=init;cls.generate=observed;sys.argv=[str(a.source),*rest];namespace['main']()

if __name__=='__main__':main()
