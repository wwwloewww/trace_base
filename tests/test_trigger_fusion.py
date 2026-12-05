import itertools
import unittest

import torch

from dormant_kv.trigger_fusion import centered_feature, fuse_cache, trigger_weights


class TriggerFusionTest(unittest.TestCase):
    def test_fused_fp32_cache_is_bitwise_invariant_to_all_mount_orders(self):
        rng = torch.Generator().manual_seed(17)
        shape = (2, 2, 32, 8)
        base = {k: torch.randn(shape, generator=rng).bfloat16() for k in ("keys", "values")}
        weights = dict(zip("abcd", (0.31, 0.01, 0.17, 0.41), strict=True))
        residuals = {name: {k: torch.randn(shape, generator=rng) for k in base} for name in weights}
        reference = fuse_cache(base, residuals, weights)
        for order in itertools.permutations(residuals):
            actual = fuse_cache(base, {k: residuals[k] for k in order}, {k: weights[k] for k in order})
            for key in base:
                self.assertEqual(actual[key].shape, shape)
                self.assertTrue(torch.equal(reference[key], actual[key]))
        dormant = fuse_cache(base, residuals, dict.fromkeys(weights, 0.0))
        for key in base:
            self.assertTrue(torch.equal(dormant[key], base[key].float()))

    def test_removed_module_recomputes_null_probability(self):
        feature = centered_feature(torch.tensor([[2., 1.]]), torch.tensor([1., 1.]))
        prototypes = torch.eye(2)
        thresholds = torch.tensor([.5, .5])
        full = trigger_weights(feature, prototypes, thresholds, .05)
        hot = trigger_weights(feature, prototypes[1:], thresholds[1:], .05)
        self.assertGreater(float(full[0, 1]), .99)
        self.assertGreater(float(hot[0, 0]), .99)
        torch.testing.assert_close(full.sum(-1), torch.ones(1))
        torch.testing.assert_close(hot.sum(-1), torch.ones(1))
