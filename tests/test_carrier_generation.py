import unittest
from types import SimpleNamespace
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from trace_base.kv_prefix import FrozenKVPrefix
from trace_base.lora import FrozenLoRA
from trace_base.generation import greedy_decode
from trace_base.student_actor import StudentActor


def backbone():
    torch.manual_seed(19)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        max_position_embeddings=128)).eval()


class CarrierGeneration(unittest.TestCase):
    def test_generation_matches_full_forward_and_identity_tracks_adapter(self):
        for adapter in [FrozenKVPrefix(backbone(),3),FrozenLoRA(backbone(),rank=4,alpha=8)]:
            ids=torch.tensor([[1,2,3]])
            output=greedy_decode(adapter,ids,eos_token_ids=[],max_new_tokens=3,max_length='model')
            expected=[]
            growing=ids
            with torch.no_grad():
                for _ in range(3):
                    token=adapter(growing,torch.ones_like(growing))[:,-1].argmax(-1)[:,None]
                    expected.append(token.item())
                    growing=torch.cat((growing,token),dim=-1)
            self.assertEqual(output['token_ids'],expected)
            self.assertEqual(output['input_positions'],3+adapter.generation_prefix_length)
            actor=StudentActor(adapter,SimpleNamespace(chat_template='test'),model_id='tiny',revision='fixed',
                weight_manifest_hash='fixture',module_ids=['skill-A'])
            before=actor.identity
            with torch.no_grad():next(iter(adapter.adapter_state().values())).add_(.01)
            self.assertNotEqual(before['prompt_sha256'],actor.identity['prompt_sha256'])
            self.assertEqual(actor.identity['carrier'],adapter.carrier_type)

    def test_lora_cannot_silently_run_as_bare(self):
        with self.assertRaisesRegex(ValueError,'cannot be labeled as bare'):
            greedy_decode(FrozenLoRA(backbone(),rank=4,alpha=8),torch.tensor([[1,2]]),
                eos_token_ids=[],max_new_tokens=2,use_prompt=False)


if __name__=='__main__':unittest.main()
