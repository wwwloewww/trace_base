import hashlib
import unittest
from dormant_kv.webshop_env import TaskGate,WebShopState,canonical,task_id,parse_action,legal_action,action_type

class WebShopContract(unittest.TestCase):
    def gate(self):
        p={'environment_seed':1000,'data_size':'small','partitions':{'train':[task_id(500)],'dev':[task_id(501)],'test':[task_id(0)]}}
        return TaskGate({**p,'manifest_sha256':hashlib.sha256(canonical(p).encode()).hexdigest()})
    def test_sealed_and_cross_split_ids_rejected(self):
        gate=self.gate();self.assertEqual(gate.require(task_id(500),'train'),500)
        for identifier,split in ((task_id(0),'train'),(task_id(0),'test'),(task_id(500),'dev')):
            with self.assertRaises(PermissionError):gate.require(identifier,split)
    def test_private_thinking_cannot_execute_an_example(self):
        text='<think>Example <action>search[wrong]</action></think><action>search[red shoes]</action>'
        self.assertEqual(parse_action(text),'search[red shoes]')
        self.assertIsNone(parse_action('<think>unfinished <action>click[buy now]</action>'))
        self.assertIsNone(parse_action('<action>search[x]</action><action>search[y]</action>'))
        self.assertIsNone(parse_action('Consider <action>search[x]</action>',thinking=True))
        self.assertEqual(parse_action('Reasoning</think><action>search[x]</action>',thinking=True),'search[x]')
    def test_dynamic_search_and_buttons(self):
        s=WebShopState('page',('search[<your query>]','click[b012345678]'),True,('b012345678',))
        self.assertTrue(legal_action('search[red shoes]',s));self.assertFalse(legal_action('click[buy now]',s))
        self.assertEqual(action_type('click[b012345678]'),'click[product]')
        self.assertEqual(action_type('click[red]'),'click[option]')

if __name__=='__main__':unittest.main()
