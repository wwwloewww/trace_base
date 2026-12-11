"""Observability/own-child cleanup adapter; no model, task or scoring changes."""
import argparse,copy,json,os,runpy,sys,time
from pathlib import Path


def index_reflection_prefixes(wire):
    """Replace exact transcript prefixes with their exclusive end indices."""
    payload = json.loads(wire[1]['content'])
    transcript = payload['messages']
    indexed = []
    for step in payload['student_turns']:
        before = step['before']
        if transcript[:len(before)] != before:
            raise ValueError('Reflection turn history is not a prefix of the transcript')
        indexed.append({**{key: value for key, value in step.items() if key != 'before'},
                        'before_message_count': len(before)})
    payload['student_turns'] = indexed
    system = wire[0]['content'] + (
        '\nThe before_message_count of each student turn is the exclusive end index '
        'of its prefix in messages. The turn had seen exactly messages[:before_message_count].'
    )
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}]


def parse_reflection_proposal(text, choices):
    from trace_base.tau2_local_protocol import parse_qwen_action

    text=parse_qwen_action(text)['content'].strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    proposal=json.loads(text)
    if not isinstance(proposal,dict) or 'turn' not in proposal:
        raise ValueError('Missing structured relay trigger')
    turn=proposal['turn']
    if turn is not None and (type(turn) is not int or turn not in choices
                            or not isinstance(proposal.get('hindsight'),str) or not proposal['hindsight'].strip()):
        raise ValueError('Invalid grounded relay trigger')
    return proposal


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a,rest=p.parse_known_args()
    from loguru import logger
    logger.disable('tau2')  # Raw events go to the private journal, never control stdout.
    namespace=runpy.run_path(str(a.source),run_name='tau2_frozen_core')
    cls=namespace['Models'];initialize=cls.__init__;generate=cls.generate
    spec=json.loads(os.environ.get('TAU2_LOCAL_SPEC','{}'))
    profile=spec.get('user_profile')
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
        reflection_wire=args[1] if role=='reflection' else None
        if profile and role=='simulator_audit':
            args=list(args);wire=copy.deepcopy(args[1]);payload=json.loads(wire[1]['content'])
            wire=[{'role':'system','content':AUDIT_SYSTEM},{'role':'user','content':json.dumps(audit_payload(payload['scenario'],payload['messages']),ensure_ascii=False)}]
            args[1]=wire
        try:
            result=raw_call(self,*args,**kwargs)
        except RuntimeError as error:
            if role != 'reflection' or 'Context exceeds native fixed model capacity' not in str(error):
                raise
            args=list(args)
            original=len(args[1][1]['content'])
            args[1]=index_reflection_prefixes(args[1])
            print(json.dumps({'reflection_prefix_indexed':True,'original_chars':original,
                'indexed_chars':len(args[1][1]['content'])}),flush=True)
            result=raw_call(self,*args,**kwargs)
        if reflection_wire is not None and spec.get('validate_relay_proposals'):
            payload=json.loads(reflection_wire[1]['content'])
            choices=[step['turn'] for step in payload['student_turns'] if step['turn']>payload['min_turn']]
            try:
                parse_reflection_proposal(result['text'],choices)
            except ValueError as error:
                repaired=index_reflection_prefixes(reflection_wire)
                repaired[0]['content']+=(
                    '\nThe previous response did not meet the turn/schema requirement. '
                    f'Choose a grounded later turn from this exact list: {choices}. '
                    'If none can be justified, use JSON turn null. Return only the requested object.'
                )
                candidate=raw_call(self,args[0],repaired,*args[2:],**kwargs)
                resolved=True
                try:
                    parse_reflection_proposal(candidate['text'],choices)
                except ValueError:
                    resolved=False
                    candidate={**candidate,'text':json.dumps({'turn':None,'hindsight':'',
                        'evidence':'No validated later trigger after the bounded format repair.'})}
                event={'relay_proposal_repair':True,'initial_error':type(error).__name__,
                       'valid_after_repair':resolved,'last_trigger':payload['min_turn']}
                with (Path(spec['output'])/'relay-proposal-repairs.jsonl').open('a') as stream:
                    stream.write(json.dumps(event)+'\n')
                print(json.dumps(event),flush=True)
                result=candidate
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
