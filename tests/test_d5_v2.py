import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from trace_base.distillation import topk_teacher_cache, forward_partition_kl
from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.onpolicy_distill import soft_prompt_sequence_losses
from trace_base.training_schedule import warmup_cosine_factor


class D5V2(unittest.TestCase):
    def test_forward_direction_and_tail_gradient(self):
        torch.manual_seed(71)
        t=torch.randn(3,11);s=torch.randn(3,11,requires_grad=True)
        cache=topk_teacher_cache(t,k=10)
        loss=forward_partition_kl(s,cache)
        expected=(t.softmax(-1)*(t.log_softmax(-1)-s.log_softmax(-1))).sum(-1)
        torch.testing.assert_close(loss,expected)
        grad=torch.autograd.grad(loss.sum(),s)[0]
        torch.testing.assert_close(grad,s.softmax(-1)-t.softmax(-1))
        coarse=forward_partition_kl(s,topk_teacher_cache(t,k=3))
        self.assertTrue(torch.all(coarse<=expected+1e-6))

    def test_think_action_equal_weight_includes_eos(self):
        torch.manual_seed(19)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128)).eval()
        adapter=FrozenSoftPrompt(model,3,seed=2)
        prefix=[1,2,3];target=[7,8,9,10,11,12]  # 10 closes think, 12 is EOS.
        cache=topk_teacher_cache(torch.randn(6,40),k=4)
        cache.update(student_input_ids=torch.tensor(prefix),target_ids=torch.tensor(target))
        actual=soft_prompt_sequence_losses(adapter,[cache],pad_token_id=0,failure_v2=True,think_end_id=10)[0]
        ids=torch.tensor([prefix+target[:-1]])
        logits=adapter(ids,torch.ones_like(ids)).logits[0,5:11]
        per_token=forward_partition_kl(logits,cache)
        expected=.5*per_token[:4].mean()+.5*per_token[4:].mean()
        torch.testing.assert_close(actual,expected)
        actual.backward();self.assertGreater(adapter.prompt.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with self.assertRaises(ValueError):
            soft_prompt_sequence_losses(adapter,[cache],pad_token_id=0,failure_v2=True,think_end_id=39)

    def test_schedule_does_not_restart_after_resume(self):
        full=[warmup_cosine_factor(s,30) for s in range(30)]
        segmented=[warmup_cosine_factor(s,30) for start in (0,5,10,20) for s in range(start,{0:5,5:10,10:20,20:30}[start])]
        self.assertEqual(full,segmented)
        self.assertAlmostEqual(full[0],1/3);self.assertEqual(full[2],1)
        self.assertEqual(full[-1],0)
        self.assertTrue(all(a>=b for a,b in zip(full[2:],full[3:])))
