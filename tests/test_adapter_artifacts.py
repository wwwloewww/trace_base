import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from safetensors.torch import save_file
from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.kv_prefix import FrozenKVPrefix
from trace_base.lora import FrozenLoRA
from trace_base.adapter_artifacts import load_d5_adapters


def backbone():
    torch.manual_seed(37)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        max_position_embeddings=128)).eval()


class AdapterArtifacts(unittest.TestCase):
    def test_roundtrip_prefix_composition_and_identity(self):
        tokenizer=SimpleNamespace(all_special_ids=[],encode=lambda *a,**k:[])
        for carrier,factory in [('soft_prompt',lambda:FrozenSoftPrompt(backbone(),3,seed=17)),
                                ('kv_prefix',lambda:FrozenKVPrefix(backbone(),3)),
                                ('lora',lambda:FrozenLoRA(backbone(),rank=4,alpha=8))]:
            adapter=factory()
            state={n:p.detach().contiguous() for n,p in adapter.named_parameters() if p.requires_grad}
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'adapter.safetensors'
                save_file(state,str(path),metadata={'identity':'fixture','carrier':carrier,'format':'d5-adapter-v1'})
                loaded=load_d5_adapters(backbone(),tokenizer,[(path,'fixture')])
                self.assertTrue(all(torch.equal(dict(loaded.named_parameters())[n],v) for n,v in state.items()))
                combined=load_d5_adapters(backbone(),tokenizer,[(path,'fixture'),(path,'fixture')])
                if carrier=='soft_prompt':self.assertEqual(len(combined.prompt),6)
                if carrier=='kv_prefix':self.assertEqual(combined.slots,6)
                with self.assertRaisesRegex(ValueError,'identity'):
                    load_d5_adapters(backbone(),tokenizer,[(path,'wrong')])

    def test_lora_composition_equals_sum_of_weight_updates(self):
        tokenizer=SimpleNamespace(all_special_ids=[],encode=lambda *a,**k:[])
        first=FrozenLoRA(backbone(),rank=4,alpha=8,seed=17)
        second=FrozenLoRA(backbone(),rank=4,alpha=8,seed=29)
        with torch.no_grad():
            for module in (first,second):
                for name,p in module.named_parameters():
                    if name.endswith('lora_b'):p.uniform_(-.02,.02)
        dense=backbone()
        with torch.no_grad():
            for name in first.adapted_names:
                a=first.backbone.get_submodule(name);b=second.backbone.get_submodule(name)
                dense.get_submodule(name).weight.add_(2*(a.lora_b@a.lora_a+b.lora_b@b.lora_a))
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for i,adapter in enumerate((first,second)):
                path=Path(directory)/f'{i}.safetensors'
                save_file({n:p.detach().contiguous() for n,p in adapter.named_parameters() if p.requires_grad},
                    str(path),metadata={'identity':str(i),'carrier':'lora','format':'d5-adapter-v1'})
                paths.append((path,str(i)))
            combined=load_d5_adapters(backbone(),tokenizer,paths)
            ids=torch.tensor([[1,2,3]])
            with torch.no_grad():
                self.assertTrue(torch.allclose(combined(ids,torch.ones_like(ids)),dense(input_ids=ids).logits,atol=1e-6))


if __name__=='__main__':unittest.main()
