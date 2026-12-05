import unittest
import torch
from trace_base.distillation import topk_teacher_cache, reverse_partition_kl


class Distillation(unittest.TestCase):
    def test_partition_is_reverse_kl_lower_bound_with_tail_gradients(self):
        torch.manual_seed(19)
        teacher=torch.randn(2,3,17)
        student=torch.randn(2,3,17,requires_grad=True)
        cache=topk_teacher_cache(teacher,k=4)
        coarse=reverse_partition_kl(student,cache)
        log_s=student.log_softmax(-1); log_t=teacher.log_softmax(-1)
        exact=(log_s.exp()*(log_s-log_t)).sum(-1)
        self.assertTrue(torch.all(coarse>=-1e-6))
        self.assertTrue(torch.all(coarse<=exact+1e-6))
        coarse.sum().backward()
        tail=torch.ones_like(student,dtype=torch.bool).scatter(-1,cache['top_ids'],False)
        self.assertGreater(student.grad[tail].abs().sum().item(),0)
        self.assertTrue(torch.allclose(reverse_partition_kl(teacher,cache),torch.zeros_like(coarse),atol=1e-6))

    def test_k_vocab_minus_one_equals_full_kl(self):
        teacher=torch.tensor([[1.,2.,-1.,0.]])
        student=torch.tensor([[2.,-1.,3.,1.]])
        approximate=reverse_partition_kl(student,topk_teacher_cache(teacher,k=3))
        p=student.log_softmax(-1);q=teacher.log_softmax(-1)
        self.assertTrue(torch.allclose(approximate,(p.exp()*(p-q)).sum(-1),atol=1e-6))


class FullSequenceCache(unittest.TestCase):
    def test_variable_prefix_and_target_lengths_match_exact_teacher_positions(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from trace_base.distillation import cache_full_sequences
        torch.manual_seed(23)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128)).eval()
        prefixes=[[1,2,3],[1,2,3,4,5]];targets=[[6,7,8,9],[10,11]]
        rows=cache_full_sequences(model,prefixes,targets,pad_token_id=0,k=4,chunk_tokens=2)
        with torch.no_grad():
            for prefix,target,cache in zip(prefixes,targets,rows):
                ids=torch.tensor([prefix+target[:-1]])
                logits=model(input_ids=ids,use_cache=False).logits[0,len(prefix)-1:,:]
                expected=topk_teacher_cache(logits,k=4)
                self.assertTrue(torch.equal(cache['target_ids'],torch.tensor(target)))
                self.assertTrue(torch.equal(cache['top_ids'],expected['top_ids']))
                self.assertTrue(torch.allclose(cache['top_logits'],expected['top_logits'],atol=1e-6))
                self.assertTrue(torch.allclose(cache['tail_logprob'],expected['tail_logprob'],atol=1e-6))

if __name__=='__main__':unittest.main()
