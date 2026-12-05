import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from trace_base.ragged_sdpa import install_ragged_sdpa
from trace_base.batched_generation import sampled_batch_decode


class RaggedSDPA(unittest.TestCase):
    def test_unequal_lengths_and_cached_decode_match_masked_reference(self):
        torch.manual_seed(37)
        config=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128)
        model=Qwen3ForCausalLM(config).eval();model.config._attn_implementation='sdpa'
        sequences=[[1,3,4],[1,5,6,7,8]];seeds=[17,23]
        options={'eos_token_ids':[],'max_new_tokens':12,'pad_token_id':0}
        reference=sampled_batch_decode(model,sequences,seeds=seeds,**options)
        install_ragged_sdpa(model)
        actual=sampled_batch_decode(model,sequences,seeds=seeds,**options)
        self.assertEqual(actual,reference)
        # Check an early-finished row while the other row continues decoding.
        options['eos_token_ids']=[actual[0]['token_ids'][0]]
        batched=sampled_batch_decode(model,sequences,seeds=seeds,**options)
        singles=[sampled_batch_decode(model,[row],seeds=[seed],**options)[0] for row,seed in zip(sequences,seeds)]
        self.assertEqual(batched,singles)
        self.assertEqual(len(batched[0]['token_ids']),1)

if __name__=='__main__':unittest.main()
