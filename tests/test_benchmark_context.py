import unittest


class FullBenchmarkContextTests(unittest.TestCase):
    def test_opt_in_preserves_full_native_prefix_scoring_beyond_nominal_context(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from dormant_kv.residual_kv import ResidualKVPrefix
        torch.manual_seed(17)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=8)).eval()
        neutral=torch.tensor([[1,2,3]]);ids=torch.tensor([[4,5,6,7,8,9,10,11,12,13]])
        adapter=ResidualKVPrefix(model,neutral)
        with self.assertRaises(ValueError):adapter.hidden_states(ids,torch.ones_like(ids))
        with torch.no_grad():expected=model(input_ids=torch.cat((neutral,ids),dim=1),use_cache=False).logits[:,3:]
        adapter.allow_context_extrapolation=True;adapter.enable_gradient_checkpointing()
        actual=model.lm_head(adapter.hidden_states(ids,torch.ones_like(ids)))
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        actual.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.adapter_state().values()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(model.config.max_position_embeddings,8)
