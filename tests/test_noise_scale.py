"""CPU tests for the policy sampler's noise_scale option (no checkpoints needed)."""
import unittest

import numpy as np
import torch

from assignment.training.planning.agent import LatentPolicyAgent
from assignment.training.training.policy import DFPolicy, PolicyConfig

D = 4


def tiny_policy():
    torch.manual_seed(0)
    return DFPolicy(PolicyConfig(latent_dim=D, context=1, horizon=4, dim=32, depth=1, heads=2, mlp=64)).eval()


def make_agent(policy, **overrides):
    agent = LatentPolicyAgent.__new__(LatentPolicyAgent)
    cfg = dict(device='cpu', _device_type='cpu', policy=policy, generate=4, execute=1, n_steps=10, lag=0,
               policy_amp=False, noise_scale=1., generator=torch.Generator('cpu').manual_seed(0))
    cfg.update(overrides)
    agent.__dict__.update(cfg)
    return agent


class NoiseScaleTest(unittest.TestCase):
    def setUp(self):
        self.policy = tiny_policy()
        self.z = torch.randn(3, 1, D, generator=torch.Generator().manual_seed(1))

    def sample(self, **kw):
        return self.policy.sample(self.z, 4, generator=torch.Generator().manual_seed(7), **kw)

    def test_default_is_bit_identical(self):
        self.assertTrue(torch.equal(self.sample(), self.sample(noise_scale=1.)))

    def test_zero_is_deterministic_and_seed_free(self):
        a = self.policy.sample(self.z, 4, generator=torch.Generator().manual_seed(1), noise_scale=0.)
        b = self.policy.sample(self.z, 4, generator=torch.Generator().manual_seed(2), noise_scale=0.)
        self.assertTrue(torch.equal(a, b))

    def test_scale_multiplies_start_noise(self):
        """With 0 solver steps the output is the start noise itself, so it must scale exactly."""
        g = lambda: torch.Generator().manual_seed(3)
        x1 = self.policy.sample(self.z, 4, n_steps=0, generator=g())
        x5 = self.policy.sample(self.z, 4, n_steps=0, generator=g(), noise_scale=.5)
        torch.testing.assert_close(x5, .5*x1)

    def test_smaller_noise_reduces_spread(self):
        z = self.z[:1].expand(64, -1, -1)
        g = lambda: torch.Generator().manual_seed(4)
        s1 = self.policy.sample(z, 4, generator=g()).std(0).mean()
        s3 = self.policy.sample(z, 4, generator=g(), noise_scale=.3).std(0).mean()
        self.assertLess(float(s3), float(s1))

    def test_agent_passes_scale(self):
        z = self.z[:1]
        a1 = make_agent(self.policy)._policy_sample(z)
        ref = self.policy.sample(z, 4, 10, 0, torch.Generator('cpu').manual_seed(0))
        self.assertTrue(torch.equal(a1, ref))  # default path unchanged
        a0 = make_agent(self.policy, noise_scale=0.)._policy_sample(z)
        ref0 = self.policy.sample(z, 4, noise_scale=0.)
        self.assertTrue(torch.equal(a0, ref0))


if __name__ == '__main__':
    unittest.main()
