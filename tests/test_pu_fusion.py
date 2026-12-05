import unittest

import torch
from torch.nn import functional as F

from dormant_kv.calibrate_pu_fusion import fit_module
from dormant_kv.trigger_fusion import equal_cache_bits, pu_active_weights, pu_cache


class PUFusionTest(unittest.TestCase):
    def test_active_set_removes_null_and_keeps_exact_zero(self):
        logits = torch.tensor([[0., 0., -2.], [1., 0., -2.], [1., 2., -2.]])
        weights = pu_active_weights(logits, .5, .5)
        torch.testing.assert_close(weights[0], torch.tensor([1.,0.,0.,0.]), rtol=0, atol=0)
        torch.testing.assert_close(weights[1], torch.tensor([0.,1.,0.,0.]), rtol=0, atol=0)
        torch.testing.assert_close(weights[2,1:3], torch.softmax(torch.tensor([2.,4.]),0))
        self.assertEqual(float(weights[2,0]), 0.)
        self.assertEqual(float(weights[2,3]), 0.)

    def test_exact_cache_for_empty_and_single_without_reconstruction(self):
        base = {'keys':torch.tensor([-0.,10000.],dtype=torch.bfloat16)}
        original = {'A':{'keys':torch.tensor([0.,1e-9],dtype=torch.bfloat16)}}
        residual = {'A':{'keys':original['A']['keys'].float()-base['keys'].float()}}
        self.assertTrue(equal_cache_bits(pu_cache(base,residual,original,{'A':0.})[1],base))
        self.assertTrue(equal_cache_bits(pu_cache(base,residual,original,{'A':1.})[1],original['A']))

    def test_fit_excludes_all_other_states_of_the_held_task(self):
        rng = torch.Generator().manual_seed(9)
        positive = F.normalize(torch.randn(9,13,generator=rng,dtype=torch.float64),dim=1)
        background = F.normalize(torch.randn(12,13,generator=rng,dtype=torch.float64),dim=1)
        labels = ['a']*3 + ['b']*3 + ['c']*3
        unlabeled = ['bg']*12
        first = fit_module(positive, background, labels, unlabeled)
        changed = positive.clone()
        changed[1:3].neg_()
        second = fit_module(changed, background, labels, unlabeled)
        torch.testing.assert_close(first['loto'][:,0],second['loto'][:,0],atol=3e-6,rtol=0)
        self.assertLess(first['max_gradient'],1e-6)
        self.assertLess(second['max_gradient'],1e-6)


if __name__ == '__main__':
    unittest.main()
