import tempfile
import unittest
import sys
from unittest.mock import patch
from pathlib import Path
from dormant_kv.benchmark_data import SealedTaskStore,freeze_manifest,stratified_split


class DeepPlanningIsolationTests(unittest.TestCase):
    def test_grade_determinism_compares_constraint_decisions_not_report_order(self):
        from dormant_kv.deepplanning_env import planning_grade_signature
        first={'all_constraints':0,'score':.5,'official_result':{'matched_count':2,'expected_count':4,
            'matched_products':['a','b'],'ground_truth_products':[{'id':'a'},{'id':'b'}]}}
        second={**first,'official_result':{**first['official_result'],'matched_products':['b','a']}}
        self.assertEqual(planning_grade_signature(first),planning_grade_signature(second))
        travel={'all_constraints':0,'score':.5,'hard_checks':{'budget':(False,'diagnostic only')}}
        changed={**travel,'hard_checks':{'budget':(True,'diagnostic only')}}
        self.assertNotEqual(planning_grade_signature(travel),planning_grade_signature(changed))

    def test_travel_grader_never_imports_API_converter_initializer(self):
        from dormant_kv.deepplanning_env import travel_grade
        with tempfile.TemporaryDirectory() as directory,patch.dict(sys.modules):
            for name in list(sys.modules):
                if name.startswith('modern_dp_travel_evaluation'):del sys.modules[name]
            root=Path(directory)/'travelplanning/evaluation';root.mkdir(parents=True)
            (root/'__init__.py').write_text('raise AssertionError("API converter must not import")\n')
            (root/'eval_converted.py').write_text(
                'def eval_commonsense(plan,meta,database_dir): return {"ok":(True,None)}\n'
                'def eval_hard(plan,meta): return {"ok":(True,None)}\n'
                'def calculate_weighted_score(x): return {"total_weighted_score":1.0}\n'
                'def calculate_hard_score(x): return {"score":1.0}\n')
            result=travel_grade(directory,{'meta_info':{}},{},root)
            self.assertEqual(result['all_constraints'],1)
    def test_exact_official_strata_and_no_test_access(self):
        strata={name:[f'{name}:{i}' for i in range(120)] for name in ['Travel-EN','Travel-ZH','Shopping-EN']}
        split=stratified_split(strata,{'train_r1':50,'train_r2':20,'dev':20,'test':30})
        self.assertEqual([len(v) for v in split['roles'].values()],[150,60,60,90])
        self.assertEqual(split,stratified_split(dict(reversed(list(strata.items()))),{'train_r1':50,'train_r2':20,'dev':20,'test':30}))
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/'split.json';freeze_manifest(file,split)
            with self.assertRaises(PermissionError):SealedTaskStore(directory,file).load('test')
        with self.assertRaises(ValueError):stratified_split({'bad':['x']},{'train_r1':50,'train_r2':20,'dev':20,'test':30})

    def test_tool_interface_enforces_required_arguments_without_API(self):
        from dormant_kv.deepplanning_env import install_tool_interface
        import jsonschema
        with patch.dict(sys.modules):
            for key in list(sys.modules):
                if key=='qwen_agent' or key.startswith('qwen_agent.'):del sys.modules[key]
            module=install_tool_interface()
            @module.register_tool('query')
            class Query(module.BaseTool):
                parameters={'type':'object','properties':{'city':{'type':'string'}},'required':['city']}
            tool=Query()
            self.assertEqual(tool._verify_json_format_args('{"city":"X"}'),{'city':'X'})
            with self.assertRaises(jsonschema.ValidationError):tool._verify_json_format_args('{}')
            with self.assertRaises(ValueError):module.register_tool('query')(Query)
            other=install_tool_interface(fresh=True)
            self.assertNotIn('query',other.TOOL_REGISTRY)
            self.assertIn('query',module.TOOL_REGISTRY)

    def test_local_episode_replays_state_and_keeps_guidance_out_of_normal_history(self):
        from dormant_kv.deepplanning_env import run_planning_episode
        class Session:
            shopping=False;max_calls=3;tools=[];instances={'query':object()};row={'id':'synthetic-train'}
            initial_messages=[{'role':'user','content':'Synthetic task'}]
            def __init__(self):self.count=0
            def state_digest(self):return str(self.count)
            def execute(self,call):self.count+=1;return 'one'
            def grade(self,messages,text):return {'all_constraints':int(text=='done'),'score':float(text=='done')}
        class Policy:
            thinking=False
            def __init__(self):self.inputs=[]
            def generate(self,messages,tools,**kwargs):
                self.inputs.append(messages)
                text='done' if any(m['role']=='tool' for m in messages) else '<tool_call>{"name":"query","arguments":{}}</tool_call>'
                return {'text':text,'token_ids':[1,2],'thinking':False,'think_closed':True,'truncated':False}
        policy=Policy();first=run_planning_episode(Session(),policy,reflection='private corrective strategy')
        self.assertTrue(first['success']);self.assertTrue(first['steps'][0]['trigger'])
        self.assertFalse(first['steps'][1]['trigger'])
        self.assertNotIn('private corrective strategy',str(first['steps'][1]['messages']))
        self.assertIn('private corrective strategy',str(first['steps'][0]['teacher_messages']))
        # Native templates render structured calls once; raw markup must not
        # also be duplicated in assistant content.
        self.assertEqual(first['messages'][1]['content'],'')
        self.assertIn('tool_calls',first['messages'][1])
        replayed=run_planning_episode(Session(),Policy(),prefix_steps=first['steps'][:1])
        self.assertTrue(replayed['success']);self.assertTrue(replayed['steps'][0]['replayed'])
        broken=first['steps'][:1];broken[0]={**broken[0],'environment_sha256':'different'}
        with self.assertRaises(ValueError):run_planning_episode(Session(),Policy(),prefix_steps=broken)

    def test_final_cap_extension_is_deterministic_and_incomplete_thinking_cannot_execute(self):
        from dormant_kv.deepplanning_env import run_planning_episode
        class Session:
            shopping=False;max_calls=1;tools=[];instances={};row={'id':'synthetic-train'}
            initial_messages=[{'role':'user','content':'Synthetic planning task'}]
            def state_digest(self):return 'same'
            def grade(self,messages,text):return {'all_constraints':int(text=='final'),'score':float(text=='final')}
        class Policy:
            thinking=False
            def __init__(self):self.caps=[]
            def generate(self,messages,tools,**kwargs):
                cap=kwargs['max_new_tokens'];self.caps.append(cap)
                return {'text':'partial' if cap==256 else 'final','token_ids':[1],
                    'thinking':False,'think_closed':True,'truncated':cap==256}
        p=Policy();result=run_planning_episode(Session(),p)
        self.assertEqual(p.caps,[256,1024]);self.assertTrue(result['success'])
        class BrokenPolicy(Policy):
            thinking=True
            def generate(self,*args,**kwargs):return {'text':'<think>unfinished','token_ids':[1],
                'thinking':True,'think_closed':False,'truncated':True}
        broken=run_planning_episode(Session(),BrokenPolicy())
        self.assertFalse(broken['success'])
        self.assertNotIn('<think>',str(broken['messages']))

    def test_approved_larger_budget_can_finish_a_thinking_tool_cycle_without_guidance_leak(self):
        from dormant_kv.deepplanning_env import run_planning_episode
        class Session:
            shopping=False;max_calls=2;tools=[];instances={'query':object()};row={'id':'synthetic-train'}
            initial_messages=[{'role':'user','content':'Synthetic task'}]
            def state_digest(self):return 'same'
            def execute(self,call):return 'observed fact'
            def grade(self,messages,text):return {'all_constraints':int(text=='done'),'score':float(text=='done')}
        class Policy:
            thinking=True
            def generate(self,messages,tools,**kwargs):
                if kwargs['max_new_tokens']<4096:
                    return {'text':'<think>unfinished','token_ids':[1],'thinking':True,'think_closed':False}
                action='done' if any(m['role']=='tool'for m in messages)else'<tool_call>{"name":"query","arguments":{}}</tool_call>'
                return {'text':'<think>reason</think>'+action,'token_ids':[1,2],'thinking':True,'think_closed':True}
        self.assertFalse(run_planning_episode(Session(),Policy())['success'])
        result=run_planning_episode(Session(),Policy(),thinking_token_cap=4096,reflection='private strategy')
        self.assertTrue(result['success']);self.assertEqual(len(result['steps']),2)
        self.assertNotIn('private strategy',str(result['steps'][1]['messages']))
        self.assertNotIn('<think>',str(result['messages']))


if __name__=='__main__':unittest.main()
