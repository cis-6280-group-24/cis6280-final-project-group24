"""The noise-search planners must decode the same scaled noise as the s4a policy."""
import unittest
import torch
from assignment.training.planning.agent import NoiseMPPIAgent
from assignment.training.planning.elite_noise import EliteNoiseRefinementAgent
from assignment.training.training.policy import DFPolicy, PolicyConfig


class S4ACompatibility(unittest.TestCase):
    def test_three_frame_scaled_decode_matches_policy(self):
        torch.manual_seed(7)
        policy = DFPolicy(PolicyConfig(latent_dim=4, context=3, horizon=4,
                                      dim=32, depth=2, heads=2, mlp=64)).eval()
        # Exercise nonzero learned dynamics rather than the zero-initialized output.
        with torch.no_grad():
            for p in policy.parameters():
                p.normal_(std=.1)
        z = torch.randn(3, 3, 4)
        for cls in (NoiseMPPIAgent, EliteNoiseRefinementAgent):
            for scale in (0., .5, 1.):
                for lag in (0, 1):
                    with self.subTest(planner=cls.__name__, scale=scale, lag=lag):
                        agent = cls.__new__(cls)
                        agent.policy, agent.n_steps, agent.lag, agent.noise_scale = policy, 10, lag, scale
                        noise = torch.randn(3, 4, 125, generator=torch.Generator().manual_seed(13))
                        ref = policy.sample(z, 4, 10, lag, torch.Generator().manual_seed(13), noise_scale=scale)
                        torch.testing.assert_close(agent.decode(z, noise), ref, rtol=0, atol=0)
