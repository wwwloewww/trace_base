"""Observability/own-child cleanup adapter; no model, task or scoring changes."""
import argparse,copy,json,os,runpy,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a,rest=p.parse_known_args()
    from loguru import logger
    logger.disable('tau2')  # Raw events go to the private journal, never control stdout.
    namespace=runpy.run_path(str(a.source),run_name='tau2_frozen_core')
    cls=namespace['Models'];initialize=cls.__init__;generate=cls.generate
    profile=json.loads(os.environ.get('TAU2_LOCAL_SPEC','{}')).get('user_profile')
    if profile:
        from modern_tau2_user_contract import REVIEW_AUDIT_PROFILE_SHA,AUDIT_SYSTEM,audit_payload,review_messages,parse_review
        if profile!={'name':'review-audit-v3','sha256':REVIEW_AUDIT_PROFILE_SHA}:raise ValueError('Unrecognized user profile')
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
    def raw_call(self,*args,**kwargs):
        started=time.monotonic();result=generate(self,*args,**kwargs)
        path=Path(json.loads(os.environ['TAU2_LOCAL_SPEC'])['output'])/'model-generations.jsonl'
        # Persist the actual draft/review before parsing: malformed review JSON
        # must remain diagnosable without resampling a different output.
        with path.open('a')as stream:stream.write(json.dumps({'arguments':args,'keywords':kwargs,'result':result},ensure_ascii=False)+'\n')
        print(json.dumps({'generation_role':result['role'],'model':result['model'],'tokens':len(result['token_ids']),
            'seconds':round(time.monotonic()-started,3),'think_closed':result['think_closed'],'truncated':result['truncated']}),flush=True)
        return result
    def observed(self,*args,**kwargs):
        role=args[0]if args else kwargs['role']
        if profile and role=='simulator_audit':
            args=list(args);wire=copy.deepcopy(args[1]);payload=json.loads(wire[1]['content'])
            wire=[{'role':'system','content':AUDIT_SYSTEM},{'role':'user','content':json.dumps(audit_payload(payload['scenario'],payload['messages']),ensure_ascii=False)}]
            args[1]=wire
        result=raw_call(self,*args,**kwargs)
        if profile and role=='user':
            wire=args[1]if len(args)>1 else kwargs['messages']
            reviewed=raw_call(self,'user_review',review_messages(wire,result['text']),thinking=False,maximum=1024,seed=17)
            value=parse_review(reviewed['text'])
            # Keep original raw draft/review in self.generations; only this
            # separate returned surface reply enters the customer transcript.
            result={**reviewed,'role':'user','text':value['customer_reply'],
                    'draft_token_ids':result['token_ids'],'review_raw_text':reviewed['text'],
                    'user_profile_sha256':REVIEW_AUDIT_PROFILE_SHA}
        return result
    cls.__init__=init;cls.generate=observed;sys.argv=[str(a.source),*rest];namespace['main']()

if __name__=='__main__':main()
