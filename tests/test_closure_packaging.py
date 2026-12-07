"""Regression coverage for the actual closure packaging and heterogeneous GEMM failures."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
import torch

ROOT=Path(__file__).resolve().parents[1]

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec)
    sys.modules[name]=result;spec.loader.exec_module(result);return result

class ClosurePackagingTests(unittest.TestCase):
    def test_grouped_lora_is_each_requests_own_update(self):
        bench=module(ROOT/'scripts/nebula/mi308x_deployment_bench.py','closure_bench_test')
        torch.manual_seed(17);base=torch.nn.Linear(6,5,bias=False);a=torch.randn(2,6);b=torch.randn(5,2)
        layer=bench.GroupedLoRA(base,a,b,8);x=torch.randn(8,3,6);actual=layer(x)
        expected=torch.stack([base(x[i])+((x[i]@a.T)@(b*(1+.01*i)).T)*2 for i in range(8)])
        torch.testing.assert_close(actual,expected)
        self.assertEqual(len({layer.a[i].data_ptr() for i in range(8)}),8)
        self.assertTrue(all(not torch.equal(layer.b[i],layer.b[j]) for i in range(8) for j in range(i)))

    def test_authorized_unseen_package_and_lora_dependency_are_present(self):
        root=ROOT/'runs/alfworld/closure_multiseed_playbook/eval/lora-s18/valid_unseen'
        plans=list(root.glob('*/plan.json'))
        if not plans:self.skipTest('Private execution bundles are not part of the public snapshot')
        candidates=[p for p in plans if json.loads(p.read_text()).get('deployment_version')==2]
        self.assertTrue(candidates)
        bundle=candidates[0].parent/'bundle';self.assertTrue((bundle/'src/trace_base/lora.py').is_file())
        env=module(bundle/'src/dormant_kv/alfworld_env.py','closure_environment_test')
        with tempfile.TemporaryDirectory() as temp:
            with ZipFile(bundle/'alfworld-games.zip') as z:z.extractall(temp)
            games=env.list_games(Path(temp),'valid_unseen')
            self.assertEqual(len(games),92)
            self.assertEqual({g.family for g in games},{'Clean','Heat','Cool','PickTwo'})

    def test_single_generation_rule_bank_fits_both_frozen_budgets(self):
        raw=ROOT/'runs/alfworld/closure_multiseed_playbook/playbook/a00/retrieved/output/smoke/raw-generation.txt'
        if not raw.exists():self.skipTest('Private one-shot bank not present')
        from transformers import AutoTokenizer
        worker=module(ROOT/'scripts/nebula/mi308x_playbook.py','closure_playbook_test')
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'work/student/Qwen3-8B',local_files_only=True)
        result=worker.render(json.loads(raw.read_text()),tokenizer)
        self.assertTrue(400<=result['compact']['tokens']<=600)
        self.assertTrue(1200<=result['family']['tokens']<=1500)
        self.assertEqual(result['compact']['rules'],12)
        self.assertIn('Cross-family decision checks',result['family']['text'])

if __name__=='__main__':unittest.main()
