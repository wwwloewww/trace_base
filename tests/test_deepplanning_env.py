import tempfile
import unittest
import sys
from unittest.mock import patch
from pathlib import Path
from dormant_kv.benchmark_data import SealedTaskStore,freeze_manifest,stratified_split


class DeepPlanningIsolationTests(unittest.TestCase):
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


if __name__=='__main__':unittest.main()
