import copy
import unittest
from pathlib import Path
import torch
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from dormant_kv.webshop_training import neutral_ids,NEUTRAL_PROMPT,schedule,draw_seed,completion_sft
from dormant_kv.residual_kv import ResidualKVPrefix
from trace_base.lora import FrozenLoRA
from dormant_kv.webshop_training import generation_inputs,inference_checkpointing_disabled

class WebShopTraining(unittest.TestCase):
    def test_multitoken_generation_matches_full_sequence_scoring(self):
        from types import SimpleNamespace
        torch.manual_seed(33)
        config=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=1,head_dim=16,max_position_embeddings=128,
            eos_token_id=None,pad_token_id=0)
        for kv in (True,False):
            base=Qwen3ForCausalLM(config).eval()
            adapter=ResidualKVPrefix(base,torch.tensor([[2,3,4]])) if kv else FrozenLoRA(base,rank=2,alpha=4)
            adapter.enable_gradient_checkpointing()
            prompt=torch.tensor([[5,6,7,8]])
            def prepare(ids):
                d=adapter.prepare_generation(ids.input_ids,ids.attention_mask)
                d['cache_position']=torch.arange(adapter.generation_prefix_length,adapter.generation_prefix_length+prompt.shape[1])
                return d,{}
            policy=SimpleNamespace(prepare_turn=prepare)
            inputs=generation_inputs(policy,SimpleNamespace(input_ids=prompt,attention_mask=torch.ones_like(prompt)))
            with torch.no_grad(),inference_checkpointing_disabled(base):
                generated=base.generate(**inputs,do_sample=False,max_new_tokens=6,return_dict_in_generate=True,output_scores=True)
                for step,score in enumerate(generated.scores):
                    full=generated.sequences[:,:prompt.shape[1]+step]
                    expected=adapter(full,torch.ones_like(full))[:,-1]
                    torch.testing.assert_close(score,expected,atol=1e-5,rtol=1e-5)
            self.assertTrue(any(getattr(m,'gradient_checkpointing',False) for m in base.modules()) if not kv else True)

    def test_neutral_chat_is_exact_32_and_zero_cache_matches_inline(self):
        tokenizer=AutoTokenizer.from_pretrained('work/student/Qwen3-8B',local_files_only=True)
        ids=neutral_ids(tokenizer);self.assertEqual(len(ids),32)
        self.assertEqual(tokenizer.decode(ids),NEUTRAL_PROMPT)
        torch.manual_seed(17)
        base=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=128)).eval()
        teacher=copy.deepcopy(base);prefix=ResidualKVPrefix(base,torch.tensor([ids]))
        self.assertTrue(all(p.dtype==torch.float32 and not torch.count_nonzero(p) for p in prefix.adapter_state().values()))
        prompt=torch.tensor([[7,8,9]])
        with torch.no_grad():
            actual=prefix(prompt,torch.ones_like(prompt))
            inline=teacher(torch.cat((torch.tensor([ids]),prompt),dim=1)).logits[:,-3:]
        torch.testing.assert_close(actual,inline,atol=1e-5,rtol=1e-5)
        prefix.enable_gradient_checkpointing();prefix(prompt,torch.ones_like(prompt)).float().square().mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum()>0 for p in prefix.adapter_state().values()))

    def test_exact_one_epoch_and_matched_seeds(self):
        batches=schedule();self.assertEqual(len(batches),47)
        for stream in (0,1):self.assertEqual(sorted(i for b in batches for i in b[stream]),list(range(188)))
        for step,(wake,_) in enumerate(batches,1):
            for rank in range(4):self.assertEqual(draw_seed(step,rank),17+step*8+rank)

    def test_lora_qwen8b_parameter_count_without_allocating_weights(self):
        config=Qwen3Config.from_pretrained('work/student/Qwen3-8B',local_files_only=True)
        with torch.device('meta'):
            base=Qwen3ForCausalLM(config);student=FrozenLoRA(base,rank=16,alpha=32)
        self.assertEqual(sum(p.numel() for p in student.adapter_state().values()),43646976)
        self.assertEqual(2*config.num_hidden_layers*config.num_key_value_heads*32*config.head_dim,2359296)

    def test_offline_loss_scores_only_completion_positions(self):
        from torch.nn import functional as F
        torch.manual_seed(19)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8)).eval()
        prompt=torch.tensor([1,2,3]);target=torch.tensor([4,5,6])
        actual=completion_sft(model,prompt,target)
        logits=model(torch.tensor([[1,2,3,4,5]])).logits[0,-3:]
        torch.testing.assert_close(actual,F.cross_entropy(logits.float(),target))

if __name__=='__main__':unittest.main()
