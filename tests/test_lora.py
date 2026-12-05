import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from dormant_kv.online_distill import EMALinear
from dormant_kv.train_sequential_lora import track_teacher
from trace_base.lora import LowRankLinear
from trace_base.lora import FrozenLoRA
from trace_base.distillation import topk_teacher_cache
from trace_base.onpolicy_distill import lora_sequence_losses


class LoRA(unittest.TestCase):
    def test_sequential_ema_reset_tracks_inherited_student_delta(self):
        base = torch.nn.Linear(7, 9, bias=False)
        student = LowRankLinear(base, rank=3, alpha=6, generator=torch.Generator().manual_seed(17))
        teacher = EMALinear(base)
        pairs = [(teacher, student)]
        with torch.no_grad():
            teacher.delta.fill_(3)
            student.lora_b.fill_(0.125)
            inherited = (student.lora_b @ student.lora_a) * student.scale
            track_teacher(pairs, 1.0)
            torch.testing.assert_close(teacher.delta, inherited)
            student.lora_b.add_(0.25)
            current = (student.lora_b @ student.lora_a) * student.scale
            track_teacher(pairs, 0.01)
            torch.testing.assert_close(teacher.delta, 0.99 * inherited + 0.01 * current)

    def test_initial_identity_full_thinking_loss_and_frozen_base(self):
        torch.manual_seed(23)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=128)).eval()
        ids=torch.tensor([[1,2,3,4]])
        with torch.no_grad():expected=model(input_ids=ids).logits
        adapter=FrozenLoRA(model,rank=4,alpha=8)
        with torch.no_grad():actual=adapter(ids,torch.ones_like(ids))
        self.assertTrue(torch.equal(expected,actual))
        self.assertEqual(len(adapter.adapted_names),14)
        adapter.enable_gradient_checkpointing()
        cache=topk_teacher_cache(torch.randn(2,40),k=4)
        cache.update(student_input_ids=torch.tensor([1,2,3]),target_ids=torch.tensor([4,5]))
        loss=lora_sequence_losses(adapter,[cache],pad_token_id=0).mean()
        loss.backward()
        gradients=[]
        for name,param in model.named_parameters():
            if name.endswith(('lora_a','lora_b')):
                self.assertTrue(param.requires_grad)
                self.assertIsNotNone(param.grad)
                gradients.append(param.grad.abs().sum())
            else:
                self.assertFalse(param.requires_grad)
                self.assertIsNone(param.grad)
        self.assertGreater(torch.stack(gradients).sum().item(),0)


if __name__=='__main__':unittest.main()
