"""CPU tests for the policy_amp flag and NoiseMPPIAgent (no checkpoints needed)."""
import contextlib
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent, NoiseMPPIAgent
from assignment.training.training.policy import DFPolicy, PolicyConfig
from tests.test_mppi import GOALS, INIT, ToyEncoder

D, A = 4, STRIDE*RAW_ACTION_DIM


class ToyFlowPolicy(torch.nn.Module):
    """Velocity v = 0.5 x, so decoding is a fixed linear map of the start noise."""
    cfg = types.SimpleNamespace(context=1, horizon=16, action_dim=A)

    def forward(self, z, x, t):
        return .5*x

    def sample(self, z, steps=None, n_steps=10, lag=0, generator=None):
        return DFPolicy.sample(self, z, steps, n_steps, lag, generator)


def tiny_policy():
    torch.manual_seed(0)
    return DFPolicy(PolicyConfig(latent_dim=D, context=1, horizon=4, dim=32, depth=1, heads=2, mlp=64)).eval()


def make_agent(policy=None, **overrides):
    agent = NoiseMPPIAgent.__new__(NoiseMPPIAgent)
    cfg = dict(device='cpu', _device_type='cpu', encoder=ToyEncoder(), policy=policy or ToyFlowPolicy(),
               a_mean=np.zeros(A, np.float32), a_std=np.ones(A, np.float32),
               z_mean=torch.zeros(D), z_std=torch.ones(D), generate=16, execute=1, n_steps=10, lag=0,
               candidates=16, tau=.25, samples=16, iters=1, sigma=.5, sigma_decay=.5, lam=.1, smooth=1,
               beta=0., w_traj=0., w_next=0., select='min', warm_start=False, policy_amp=False,
               generator=torch.Generator().manual_seed(0), goals=None)
    cfg.update(overrides)
    for k, v in cfg.items():
        setattr(agent, k, v)
    agent._autocast = contextlib.nullcontext
    agent._set_bounds()
    return agent


class PolicySamplingTests(unittest.TestCase):
    def test_decode_reproduces_policy_sample_from_the_same_noise(self):
        policy = tiny_policy()
        z = torch.randn(3, 1, D)
        for lag in (0, 1):
            agent = make_agent(policy, generate=4, lag=lag)
            expected = policy.sample(z, 4, 10, lag, torch.Generator().manual_seed(7))
            noise = torch.randn(3, 4, A, generator=torch.Generator().manual_seed(7))
            torch.testing.assert_close(agent.decode(z, noise), expected)

    def test_policy_amp_false_matches_plain_sampling(self):
        policy = tiny_policy()
        agent = LatentPolicyAgent.__new__(LatentPolicyAgent)
        agent.policy, agent.generate, agent.n_steps, agent.lag = policy, 4, 10, 0
        agent.policy_amp, agent._device_type = False, 'cpu'
        agent.generator = torch.Generator().manual_seed(3)
        z = torch.randn(2, 1, D)
        expected = policy.sample(z, 4, 10, 0, torch.Generator().manual_seed(3))
        torch.testing.assert_close(agent._policy_sample(z), expected)

    def test_stub_agents_without_the_flag_still_sample_in_fp32(self):
        agent = LatentPolicyAgent.__new__(LatentPolicyAgent)
        self.assertIsInstance(agent._policy_context(), contextlib.nullcontext)


class NoiseMPPITests(unittest.TestCase):
    def test_step_returns_one_clipped_block_and_is_deterministic(self):
        runs = []
        for _ in range(2):
            agent = make_agent()
            agent.reset(GOALS, INIT, seed=100038)
            runs.append(np.stack([agent.step(INIT+.1*k) for k in range(3)]))
        self.assertEqual(runs[0].shape, (3, STRIDE, RAW_ACTION_DIM))
        self.assertTrue(np.all(np.abs(runs[0]) <= 1))
        np.testing.assert_array_equal(*runs)

    def test_iters_zero_is_best_of_n(self):
        agent = make_agent(iters=0)
        agent.reset(GOALS, INIT, seed=5)
        agent.frames = [torch.zeros(D)]
        z = torch.zeros(1, 1, D)
        chosen = agent.plan_noise(z)
        noise = torch.randn(16, 16, A, generator=torch.Generator().manual_seed(5))
        chunks = agent.decode(z.expand(16, -1, -1), noise)
        cost, _ = agent._cost(chunks, chunks)
        torch.testing.assert_close(chosen, chunks[int(cost.argmin())])

    def test_search_improves_on_best_policy_sample(self):
        for select in ('min', 'best', 'mean'):
            agent = make_agent(select=select, iters=2)
            agent.reset(GOALS, INIT, seed=11)
            agent.frames = [torch.zeros(D)]
            z = torch.zeros(1, 1, D)
            noise = torch.randn(16, 16, A, generator=torch.Generator().manual_seed(11))
            _, final = agent._cost(*(2*[agent.decode(z.expand(16, -1, -1), noise)]))
            agent.generator.manual_seed(11)
            agent.plan_noise(z)
            if select == 'mean':
                self.assertTrue(torch.isfinite(agent.last_distance))
            else:
                self.assertLess(float(agent.last_distance), float(final.min()), select)

    def test_rejects_unknown_select(self):
        with mock.patch('assignment.training.planning.agent.MPPIPlanningAgent.__init__', return_value=None):
            with self.assertRaises(ValueError):
                NoiseMPPIAgent('x.pt', 'cpu', select='median')

    def test_evaluator_accepts_mppi_noise(self):
        from assignment.training.planning import evaluate
        self.assertIn('mppi_noise', evaluate.GOAL_KINDS)
        with mock.patch.object(sys, 'argv', ['evaluate', 'x.pt', '--kind', 'mppi_noise']), \
                mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            evaluate.main()


if __name__ == '__main__':
    unittest.main()
