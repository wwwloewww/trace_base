import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from trace_base.batched_generation import sampled_batch_decode


class BatchedGeneration(unittest.TestCase):
    def test_left_padding_and_per_row_rng_match_individual_decoding(self):
        torch.manual_seed(7)
        config=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
            head_dim=8,max_position_embeddings=128)
        model=Qwen3ForCausalLM(config).eval()
        rows=[[1,3,4],[1,5,6,7,8]];seeds=[17,23]
        options={'eos_token_ids':[39],'max_new_tokens':12,'pad_token_id':0}
        batched=sampled_batch_decode(model,rows,seeds=seeds,**options)
        singles=[sampled_batch_decode(model,[row],seeds=[seed],**options)[0] for row,seed in zip(rows,seeds)]
        self.assertEqual(batched,singles)
        # Different stop times must not consume another row's RNG or truncate it.
        stop=singles[0]['token_ids'][0]
        options['eos_token_ids']=[stop]
        batched=sampled_batch_decode(model,rows,seeds=seeds,**options)
        singles=[sampled_batch_decode(model,[row],seeds=[seed],**options)[0] for row,seed in zip(rows,seeds)]
        self.assertEqual(batched,singles)
        self.assertEqual(len(batched[0]['token_ids']),1)

if __name__=='__main__':unittest.main()
