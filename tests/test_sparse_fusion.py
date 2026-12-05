import itertools
import unittest

import torch

from dormant_kv.calibrate_sparse_fusion import loto_scores, select_candidate, threshold_gate
from dormant_kv.trigger_fusion import equal_cache_bits, sparse_cache, truncated_boltzmann


class SparseFusionTest(unittest.TestCase):
    def test_zero_and_negative_margins_are_exactly_inactive(self):
        weights = truncated_boltzmann(torch.tensor([[0., -1.], [.1, 0.]]), .02)
        torch.testing.assert_close(weights[0], torch.tensor([1., 0., 0.]), rtol=0, atol=0)
        self.assertEqual(float(weights[1, 2]), 0.)
        ratio = float(weights[1, 1] / weights[1, 0])
        self.assertAlmostEqual(ratio, 148.413159, places=3)

    def test_dormant_cache_preserves_signed_zero_and_active_order_is_invariant(self):
        base = {'keys': torch.tensor([-0., 1., -1.], dtype=torch.bfloat16)}
        residuals = {'A': {'keys': torch.tensor([.1, .2, .3])},
                     'B': {'keys': torch.tensor([.2, .3, .4])},
                     'C': {'keys': torch.tensor([-.1, -.2, -.3])}}
        _, dormant = sparse_cache(base, residuals, dict.fromkeys(residuals, 0.))
        self.assertTrue(equal_cache_bits(dormant, base))
        self.assertTrue(torch.signbit(dormant['keys'][0]))
        weights = {'A': .35, 'B': .15, 'C': 0.}
        expected = sparse_cache(base, residuals, weights)[0]
        for order in itertools.permutations(weights):
            state, _ = sparse_cache(base, residuals, {key: weights[key] for key in order})
            self.assertTrue(equal_cache_bits(state, expected))

    def test_loto_excludes_every_state_with_held_task_id(self):
        features = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
        scores = loto_scores(features, ['a', 'a', 'b'])
        torch.testing.assert_close(scores, torch.zeros(3), rtol=0, atol=0)

    def test_gate_cannot_release_a_failed_configuration(self):
        rows = [{ 'min_target': .99, 'max_off': .05, 'min_removed_null': .99},
                { 'min_target': .81, 'max_off': .04, 'min_removed_null': .8}]
        for row in rows:
            row['targets_met'] = threshold_gate(**row)
        self.assertIsNone(select_candidate(rows[:1]))
        self.assertIs(select_candidate(rows), rows[1])


if __name__ == '__main__':
    unittest.main()
