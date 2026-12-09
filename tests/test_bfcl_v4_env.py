import json
import tempfile
import unittest
from pathlib import Path

from dormant_kv.benchmark_data import SealedTaskStore,freeze_manifest,stratified_split
from dormant_kv.bfcl_env import parse_calls,serializable_details


class BFCLIsolationTests(unittest.TestCase):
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
