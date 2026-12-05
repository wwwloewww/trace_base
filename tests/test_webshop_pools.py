"""A partial reward or unchanged correction must never enter strict wake."""
from dataclasses import asdict
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from dormant_kv.webshop_env import TaskGate,WebShopState,canonical,task_id
import hashlib

spec=importlib.util.spec_from_file_location('assemble_webshop_pools',Path(__file__).resolve().parents[1]/'scripts/assemble_webshop_pools.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class WebShopPools(unittest.TestCase):
    def fixture(self):
        identifier=task_id(500)
        p={'environment_seed':1000,'data_size':'small','partitions':{'train':[identifier],'dev':[],'test':[task_id(0)]},'train_cohort':[identifier]}
        gate=TaskGate({**p,'manifest_sha256':hashlib.sha256(canonical(p).encode()).hexdigest()})
        state=asdict(WebShopState('results',('click[b012345678]','click[back to search]'),False,()))
        first={'state':state,'admissible':True,'action':'click[b012345678]','action_type':'click[product]',
            'reflection_injected':True,'prefix_sha256':hashlib.sha256(b's').hexdigest(),'student_prompt':'s','generation_prompt':'s advice','step':1}
        second={'state':asdict(WebShopState('product',('click[buy now]',),False,())),
            'admissible':True,'action':'click[buy now]','action_type':'click[Buy Now]','reflection_injected':False,
            'prefix_sha256':hashlib.sha256(b'next').hexdigest(),'student_prompt':'next','generation_prompt':'next','step':2}
        row={'task_id':identifier,'attempt':1,'terminal_score':1.0,'corrected_action':first['action'],
            'original_action':'click[back to search]','student_prompt':'s','teacher_prompt':'s advice',
            'reflection':'advice','prefix_sha256':first['prefix_sha256'],'action_type':'click[product]'}
        root={'attempt':0,'depth':0,'parent':None,'replayed_steps':0,'success':False,'score':0.5,
            'turns':[{**first,'action':'click[back to search]','reflection_injected':False}]}
        branch={'attempt':1,'depth':1,'parent':0,'replayed_steps':0,'success':True,'score':1.0,'turns':[first,second]}
        return gate,{'task_id':identifier,'attempts':[root,branch],'flips':[row]}
    def apply(self,gate,record):
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/'record.json';file.write_text(json.dumps(record))
            return module.assemble([file],gate)
    def test_strict_flip_and_only_unhinted_continuation(self):
        gate,record=self.fixture();wake,dorm,summary=self.apply(gate,record)
        self.assertEqual(len(wake),1);self.assertEqual(len(dorm),1)
        self.assertEqual(dorm[0]['action'],'click[buy now]')
        self.assertEqual(dorm[0]['student_prompt'],dorm[0]['teacher_prompt'])
    def test_partial_reward_and_unchanged_action_are_rejected(self):
        for kind in ('partial','unchanged'):
            gate,record=self.fixture()
            if kind=='partial':record['attempts'][1]['score']=0.9
            else:record['flips'][0]['original_action']=record['flips'][0]['corrected_action']
            with self.assertRaises(AssertionError):self.apply(gate,record)

if __name__=='__main__':unittest.main()
