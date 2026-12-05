import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from trace_base.soft_prompt import FrozenSoftPrompt
from trace_base.distillation import topk_teacher_cache, reverse_partition_kl
from trace_base.onpolicy_distill import soft_prompt_sequence_losses, kv_prefix_sequence_losses, failure_anchor_objective


class OnPolicyLoss(unittest.TestCase):
    def test_kv_prefix_full_target_alignment(self):
        from trace_base.kv_prefix import FrozenKVPrefix
        torch.manual_seed(41)
        backbone=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128)).eval()
        adapter=FrozenKVPrefix(backbone,3)
        adapter.enable_gradient_checkpointing()
        cache=topk_teacher_cache(torch.randn(3,40),k=4)
        cache.update(student_input_ids=torch.tensor([1,2,3]),target_ids=torch.tensor([4,5,6]))
        actual=kv_prefix_sequence_losses(adapter,[cache],pad_token_id=0)[0]
        ids=torch.tensor([[1,2,3,4,5]])
        expected=reverse_partition_kl(adapter(ids,torch.ones_like(ids))[0,2:],cache).mean()
        self.assertTrue(torch.allclose(actual,expected,atol=1e-6))
        actual.backward()
        self.assertGreater(adapter.keys.grad.abs().sum().item(),0)

    def test_full_target_positions_and_prompt_only_gradients(self):
        torch.manual_seed(43)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=40, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=128)).eval()
        adapter = FrozenSoftPrompt(model, 3, seed=2)
        caches = []
        for prefix, target in [([1,2,3], [7,8,9,10]), ([1,2,3,4,5], [11,12])]:
            cache = topk_teacher_cache(torch.randn(len(target),40), k=4)
            cache.update(student_input_ids=torch.tensor(prefix), target_ids=torch.tensor(target))
            caches.append(cache)
        losses = soft_prompt_sequence_losses(adapter, caches, pad_token_id=0)
        expected = []
        for cache in caches:
            prefix, target = cache['student_input_ids'], cache['target_ids']
            ids = torch.cat([prefix, target[:-1]])[None]
            logits = adapter(ids, torch.ones_like(ids)).logits[0]
            start = len(prefix)-1+len(adapter.prompt)
            expected.append(reverse_partition_kl(logits[start:start+len(target)], cache).mean())
        self.assertTrue(torch.allclose(losses, torch.stack(expected), atol=1e-6))
        losses.mean().backward()
        self.assertGreater(adapter.prompt.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_separate_state_means_and_zero_anchor_ablation(self):
        failure = torch.tensor([2.,4.], requires_grad=True)
        anchors = torch.tensor([1.,2.,3.], requires_grad=True)
        objective = failure_anchor_objective(failure, anchors, .5)
        self.assertEqual(objective.item(), 4.)
        objective.backward()
        self.assertTrue(torch.allclose(failure.grad, torch.tensor([.5,.5])))
        self.assertTrue(torch.allclose(anchors.grad, torch.full((3,), 1/6)))
        self.assertEqual(failure_anchor_objective(failure, None, 0).item(), 3.)


if __name__ == '__main__':
    unittest.main()
