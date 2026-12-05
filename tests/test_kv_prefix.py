from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config,Qwen3ForCausalLM

from dormant_kv.attention_probe import StaticProbePrefix, measure_attention
from dormant_kv.online_distill import completion_forward_kl
from dormant_kv.reparameterized_kv import ReparameterizedKVPrefix
from dormant_kv.residual_kv import ResidualKVPrefix
from dormant_kv.routing import DormantRoute
from dormant_kv.train_lora import lr_multiplier, rotating_batches
from trace_base.kv_prefix import FrozenKVPrefix, concatenate_static_kv


def model():
    torch.manual_seed(19)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        max_position_embeddings=128)).eval()


class KVPrefix(unittest.TestCase):
    def test_round2_frozen_parent_is_exact_and_only_residual_gets_gradients(self):
        backbone = model().to(torch.bfloat16)
        parent = {k: torch.randn(2, 2, 32, 8, dtype=torch.bfloat16) for k in ('keys', 'values')}
        prefix = ResidualKVPrefix(backbone, base_state=parent)
        for k,v in prefix.materialize().items():
            self.assertTrue(torch.equal(v.view(torch.int16), parent[k].view(torch.int16)))
        sum(v.float().square().sum() for v in prefix.materialize().values()).backward()
        self.assertTrue(all(v.grad is not None and torch.count_nonzero(v.grad[:, :, :1]) for v in prefix.adapter_state().values()))
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        self.assertTrue(all(v.grad is None for v in (prefix.initial_keys, prefix.initial_values)))

    def test_round2_streams_are_balanced_without_replacement_within_each_epoch(self):
        schedule = list(rotating_batches(((19, 2), (182, 2), (182, 4)), 17, 36))
        self.assertEqual(len(schedule), 36)
        for draws in schedule:
            self.assertEqual([len(set(rows)) for rows in draws], [2, 2, 4])
        fresh = [r for batch in schedule for r in batch[0]]
        self.assertEqual(len(set(fresh[:19])), 19)
        self.assertEqual(len(set(fresh[19:38])), 19)
        self.assertEqual(len({r for batch in schedule for r in batch[1]}), 72)
        self.assertEqual(len({r for batch in schedule for r in batch[2]}), 144)

    def test_sink_frozen_route_matches_native_mass_and_only_updates_keys(self):
        prefix = ResidualKVPrefix(model(), torch.tensor([[1, 2, 3]]), freeze_sink=True)
        ids = torch.tensor([[6, 7, 8, 9]])
        policy = SimpleNamespace(encode=lambda *_: SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids)))
        route = DormantRoute(policy, prefix, [["a"], ["b"], ["c"]], 5.0, 5.0, 0.10)
        self.assertEqual(set(prefix.adapter_state()), {"delta_keys_content", "delta_values_content"})
        self.assertEqual(prefix.delta_keys_content.shape[2], 2)
        alpha = route.alpha("prompt")
        expected = measure_attention(prefix, ids, 4, [3], groups=(1, 2))
        torch.testing.assert_close(alpha, expected[..., 1].mean())
        alpha.backward()
        self.assertIsNone(prefix.delta_values_content.grad)
        self.assertGreater(prefix.delta_keys_content.grad.abs().sum().item(), 0)
        with torch.no_grad():
            prefix.delta_keys_content.add_(0.1)
            prefix.delta_values_content.sub_(0.1)
            state = prefix.materialize()
            torch.testing.assert_close(state["keys"][:, :, :1], prefix.initial_keys[:, :, :1], atol=0, rtol=0)
            torch.testing.assert_close(state["values"][:, :, :1], prefix.initial_values[:, :, :1], atol=0, rtol=0)

    def test_shared_attention_partition_and_single_cache_swap(self):
        backbone = model()
        prefix = StaticProbePrefix(backbone, {k: torch.zeros(2, 2, 9, 8) for k in ("keys", "values")})
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            for wrapped in backbone.model.layers:
                wrapped.layer.self_attn.q_proj.weight.zero_()
        shared = measure_attention(prefix, ids, 3, [2, 3], groups=(1, 2, 2, 2, 2))
        expected = torch.tensor([[1, 2, 2, 2, 2, 3, 0], [1, 2, 2, 2, 2, 3, 1]])
        expected = expected / expected.sum(-1, keepdim=True)
        torch.testing.assert_close(shared, expected.expand_as(shared))
        prefix.load_cache({k: torch.zeros(2, 2, 3, 8) for k in ("keys", "values")})
        single = measure_attention(prefix, ids, 3, [2, 3], groups=(1, 2))
        expected = torch.tensor([[1, 2, 3, 0], [1, 2, 3, 1]])
        expected = expected / expected.sum(-1, keepdim=True)
        torch.testing.assert_close(single, expected.expand_as(single))

    def test_post_rope_probe_matches_uniform_gqa_and_prefix_offset(self):
        adapter = FrozenKVPrefix(model(), 8)
        with torch.no_grad():
            adapter.keys.zero_()
            for wrapped in adapter.backbone.model.layers:
                wrapped.layer.self_attn.q_proj.weight.zero_()
        masses = measure_attention(adapter, torch.tensor([[1, 2, 3, 4]]), 3, [2, 3], block_size=2)
        self.assertEqual(masses.shape, (2, 2, 10))
        expected = torch.tensor([[1 / 11] * 8 + [3 / 11, 0], [1 / 12] * 8 + [3 / 12, 1 / 12]])
        torch.testing.assert_close(masses, expected.expand_as(masses), atol=1e-6, rtol=0)

    def test_exported_four_block_concat_is_invariant_to_order(self):
        ids = torch.tensor([[1, 2, 3, 4], [1, 2, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        with TemporaryDirectory() as directory, torch.no_grad():
            paths = []
            for index in range(4):
                block = FrozenKVPrefix(model(), 3, seed=17 + index)
                path = Path(directory) / f"module-{index}.safetensors"
                save_file({key: value.to(torch.bfloat16) for key, value in block.adapter_state().items()}, path)
                paths.append(path)
            states = [load_file(path) for path in paths]
            for dtype, atol, rtol in ((torch.float32, 2e-6, 1e-5), (torch.bfloat16, 2e-3, 1.6e-2)):
                logits = []
                for order in (states, states[::-1]):
                    joined = concatenate_static_kv(order)
                    adapter = FrozenKVPrefix(model().to(dtype), 12)
                    for key, param in adapter.adapter_state().items():
                        param.copy_(joined[key])
                    logits.append(adapter(ids, mask))
                torch.testing.assert_close(*logits, atol=atol, rtol=rtol)

    def test_residual_exports_native_prompt_cache_and_identical_updated_logits(self):
        prefix_ids = torch.tensor([[1, 2, 3]])
        bare = model().to(torch.bfloat16)
        adapter = ResidualKVPrefix(model().to(torch.bfloat16), prefix_ids)
        parameters = list(adapter.adapter_state().values())
        self.assertEqual({name for name, weight in adapter.named_parameters() if weight.requires_grad},
                         {"delta_keys", "delta_values"})
        self.assertTrue(all(not torch.count_nonzero(weight) for weight in parameters))
        ids = torch.tensor([[7, 8, 9, 10], [5, 6, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "kv-prefix.safetensors"
            with torch.no_grad():
                cache = bare.model(input_ids=prefix_ids, use_cache=True).past_key_values
                save_file(adapter.materialize(), path)
                exported = load_file(path)
                for name in ("keys", "values"):
                    expected = torch.stack([getattr(layer, name)[0] for layer in cache.layers])
                    self.assertEqual(exported[name].dtype, torch.bfloat16)
                    torch.testing.assert_close(exported[name], expected, atol=0, rtol=0)

            optimizer = torch.optim.AdamW(parameters, lr=2e-3)
            adapter(ids, mask).float().square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in parameters))
            self.assertTrue(all(p.grad is None for p in adapter.backbone.parameters()))
            optimizer.step()
            static = FrozenKVPrefix(bare, slots=3)
            with torch.no_grad():
                save_file(adapter.materialize(), path)
                saved = load_file(path)
                self.assertTrue(any(not torch.equal(saved[key], exported[key]) for key in saved))
                for key, parameter in static.adapter_state().items():
                    parameter.copy_(saved[key])
                torch.testing.assert_close(adapter(ids, mask), static(ids, mask), atol=0, rtol=0)

    def test_no_think_forward_kl_scores_short_completions_and_opening_tokens(self):
        student = model()
        teacher = model().requires_grad_(False)
        student_prompt = torch.tensor([1, 2, 3])
        teacher_prompt = torch.tensor([4, 5, 6])
        for completion in (torch.tensor([39]), torch.tensor([27, 11, 29, 17, 39])):
            student.zero_grad()
            loss = completion_forward_kl(student, teacher, student_prompt, teacher_prompt, completion,
                                         skip_tokens=0)
            with torch.no_grad():
                student_ids = torch.cat((student_prompt, completion[:-1])).unsqueeze(0)
                teacher_ids = torch.cat((teacher_prompt, completion[:-1])).unsqueeze(0)
                student_logits = student(student_ids).logits[0, student_prompt.numel() - 1:]
                teacher_logits = teacher(teacher_ids).logits[0, teacher_prompt.numel() - 1:]
                expected = torch.nn.functional.kl_div(
                    student_logits.log_softmax(-1), teacher_logits.log_softmax(-1),
                    log_target=True, reduction="batchmean")
                self.assertEqual(student_logits.shape[0], completion.numel())
                torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertGreater(loss.item(), 0)
            self.assertGreater(student.lm_head.weight.grad.abs().sum().item(), 0)

    def test_projected_prefix_exports_identical_forward_logits(self):
        projected = ReparameterizedKVPrefix(model().to(torch.bfloat16), 3, width=16, seed=7)
        static = FrozenKVPrefix(model().to(torch.bfloat16), 3)
        ids = torch.tensor([[1, 2, 3, 4], [1, 2, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        parameters = list(projected.adapter_state().values())
        optimizer = torch.optim.AdamW(parameters, lr=5e-4)
        projected(ids, mask).float().square().mean().backward()
        for parameter in parameters:
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in projected.backbone.parameters()))
        optimizer.step()

        with TemporaryDirectory() as directory, torch.no_grad():
            checkpoint = Path(directory) / "kv-prefix.safetensors"
            save_file(projected.materialize(), checkpoint)
            exported = load_file(checkpoint)
            self.assertEqual(set(exported), {"keys", "values"})
            for key, target in static.adapter_state().items():
                self.assertEqual(exported[key].shape, (2, 2, 3, 8))
                target.copy_(exported[key])
            torch.testing.assert_close(projected(ids, mask), static(ids, mask), atol=0, rtol=0)

    def test_explicit_warmup_and_nonzero_cosine_floor(self):
        multipliers = [lr_multiplier(step, 24, 4, 0.1) for step in range(1, 25)]
        self.assertEqual(multipliers[:4], [0.25, 0.5, 0.75, 1.0])
        self.assertEqual(multipliers[-1], 0.1)
        self.assertTrue(all(a > b for a, b in zip(multipliers[3:], multipliers[4:])))

    def test_checkpoint_gradients_match_and_backbone_frozen(self):
        plain=FrozenKVPrefix(model(),3,seed=7)
        checked=FrozenKVPrefix(model(),3,seed=7)
        checked.enable_gradient_checkpointing()
        ids=torch.tensor([[1,2,3,4],[1,2,0,0]])
        mask=torch.tensor([[1,1,1,1],[1,1,0,0]])
        outputs=[]
        for adapter in [plain,checked]:
            output=adapter(ids,mask)
            output[:,:2].square().sum().backward()
            self.assertGreater(adapter.keys.grad.abs().sum().item(),0)
            self.assertGreater(adapter.values.grad.abs().sum().item(),0)
            self.assertTrue(all(p.grad is None for p in adapter.backbone.parameters()))
            outputs.append(output)
        self.assertTrue(torch.allclose(*outputs,atol=1e-6))
        self.assertTrue(torch.allclose(plain.keys.grad,checked.keys.grad,atol=1e-6))
        self.assertTrue(torch.allclose(plain.values.grad,checked.values.grad,atol=1e-6))

    def test_cached_decode_matches_full_and_composition_length(self):
        adapter=FrozenKVPrefix(model(),3,seed=7)
        second=FrozenKVPrefix(model(),2,seed=11)
        ids=torch.tensor([[1,2,3,4]])
        with torch.no_grad():
            expected=adapter(ids,torch.ones_like(ids))[:,-1]
            cache=adapter.prefix_cache(1,writable=True)
            adapter.backbone(input_ids=ids[:,:-1],attention_mask=torch.ones(1,6,dtype=torch.long),
                past_key_values=cache,use_cache=True)
            actual=adapter.backbone(input_ids=ids[:,-1:],attention_mask=torch.ones(1,7,dtype=torch.long),
                past_key_values=cache,use_cache=True).logits[:,-1]
            self.assertTrue(torch.allclose(expected,actual,atol=1e-6))
            combined=adapter.prefix_cache(1,additional=(second,))
            self.assertEqual(combined.get_seq_length(),5)
            self.assertTrue(torch.equal(combined.layers[0].keys[0,:,:3],adapter.keys[0]))
            self.assertTrue(torch.equal(combined.layers[0].keys[0,:,3:],second.keys[0]))
            adapter(ids,torch.ones_like(ids),additional=(second,))
            self.assertEqual(combined.get_seq_length(),5)


if __name__=='__main__':unittest.main()
