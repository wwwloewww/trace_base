import json
import tempfile
import unittest
import copy
import sys
from types import ModuleType
from unittest.mock import patch
from pathlib import Path

from dormant_kv.benchmark_data import SealedTaskStore,freeze_manifest,stratified_split
from dormant_kv.bfcl_env import parse_calls,serializable_details,visible_reply


class BFCLIsolationTests(unittest.TestCase):
    def test_generated_eos_is_not_duplicated_inside_history_content(self):
        raw='<think>internal</think>Which item?<|im_end|>'
        self.assertEqual(visible_reply(raw),'Which item?')
        self.assertEqual(raw,'<think>internal</think>Which item?<|im_end|>')

    def test_rollback_replays_state_and_keeps_experience_on_trigger_only(self):
        import dormant_kv.bfcl_env as env
        fake={name:ModuleType(name) for name in ['bfcl_eval','bfcl_eval.constants',
            'bfcl_eval.constants.default_prompts','bfcl_eval.eval_checker',
            'bfcl_eval.eval_checker.multi_turn_eval','bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils']}
        fake['bfcl_eval.constants.default_prompts'].DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC='Tools updated.'
        state=[]
        def execute(calls,*args,**kwargs):
            state.extend(calls);return [str(len(state)) for _ in calls],{}
        fake['bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils'].execute_multi_turn_func_call=execute
        task={'id':'multi_turn_base_fixture','function':[{'name':'take'},{'name':'put'}],
              'initial_config':{},'involved_classes':[],
              'question':[[{'role':'user','content':'Take x'}],[{'role':'user','content':'Put x'}]]}
        texts=['<tool_call>{"name":"take","arguments":{"item":"x"}}</tool_call>','Done.',
               '<tool_call>{"name":"put","arguments":{"item":"x"}}</tool_call>','Done.']
        class Policy:
            def __init__(self,texts):self.texts=iter(texts);self.seen=[]
            def generate(self,messages,tools,seed):
                self.seen.append(copy.deepcopy(messages));return {'text':next(self.texts),'token_ids':[1]}
        with patch.dict(sys.modules,fake),patch.object(env,'reset_runtime',side_effect=state.clear),\
             patch.object(env,'tool_schemas',side_effect=copy.deepcopy),\
             patch.object(env,'openai_tools',side_effect=copy.deepcopy),\
             patch.object(env,'official_grade',return_value={'valid':True}):
            root=env.run_episode(task,{},Policy(texts))
            policy=Policy(texts[2:]);branch=env.run_episode(task,{},policy,
                prefix_steps=root['steps'][:2],reflection='Use the observed item identifier.')
            self.assertEqual(len(policy.seen),2)
            self.assertIn('Counterfactual experience',policy.seen[0][0]['content'])
            self.assertNotIn('Counterfactual experience',policy.seen[1][0]['content'])
            self.assertEqual(branch['steps'][2]['messages'],root['steps'][2]['messages'])
            self.assertEqual([s['trigger'] for s in branch['steps']],[False,False,True,False])
            bad=copy.deepcopy(root['steps'][:1]);bad[0]['messages'][0]['content']='different state'
            with self.assertRaisesRegex(ValueError,'exact visible state'):
                env.run_episode(task,{},Policy([]),prefix_steps=bad)

    def test_partition_cannot_leak_test_into_training_or_be_replaced(self):
        strata={f'category{i}':[f'{i}:{j}' for j in range(200)] for i in range(5)}
        split=stratified_split(strata,{'train_r1':80,'train_r2':40,'dev':30,'test':50})
        self.assertEqual([len(v) for v in split['roles'].values()],[400,200,150,250])
        identities=[x['id'] for rows in split['roles'].values() for x in rows]
        self.assertEqual(len(identities),len(set(identities)))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);file=root/'split.json';freeze_manifest(file,split)
            self.assertEqual(file.stat().st_mode & 0o222,0)
            with self.assertRaisesRegex(ValueError,'replace'):freeze_manifest(file,{**split,'seed':18})
            # No test file exists: the permission check must happen before open.
            with self.assertRaises(PermissionError):SealedTaskStore(root,file).load('test')
            store=SealedTaskStore(root,file);release=root/'release.json'
            release.write_text(json.dumps({'split_sha256':store.split_sha256,
                'all_final_checkpoints_frozen':True,'dev_engineering_checks_passed':True,
                'final_groups':{'Bare':'0'*64}}))
            with self.assertRaises(PermissionError):store.load('test',release=release)

    def test_calls_are_json_literals_and_schema_names_only(self):
        text='<tool_call>{"name":"take","arguments":{"item":"x\u0027); exit(); #"}}</tool_call>'
        call=parse_calls(text,{'take'})[0]['official_call']
        import ast
        node=ast.parse(call,mode='eval').body
        self.assertEqual(node.func.id,'take')
        self.assertIsInstance(node.keywords[0].value,ast.Constant)
        for text in ['<tool_call>{"name":"__import__","arguments":{}}</tool_call>',
                     '<tool_call>{"name":"take","arguments":{}}']:
            with self.assertRaises(ValueError):parse_calls(text,{'take'})

    def test_official_directory_failure_details_are_serializable(self):
        from types import SimpleNamespace
        root=SimpleNamespace(name='root',parent=None,contents={})
        child=SimpleNamespace(name='child',parent=root,contents={})
        root.contents['child']=child
        result={'valid':False,'details':{'model_root':root}}
        left=json.dumps(serializable_details(result),sort_keys=True)
        self.assertEqual(left,json.dumps(serializable_details(result),sort_keys=True))
        self.assertFalse(json.loads(left)['valid'])
        self.assertEqual(json.loads(left)['details']['model_root']['attributes']['contents']['child']['attributes']['parent'],'root')


if __name__=='__main__':unittest.main()
