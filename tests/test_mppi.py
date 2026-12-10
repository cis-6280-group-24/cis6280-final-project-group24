"""CPU tests for MPPIPlanningAgent with a toy linear world model (no checkpoints needed)."""
import contextlib
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import MPPIPlanningAgent

D, A = 4, STRIDE*RAW_ACTION_DIM


class ToyEncoder:
    """Latent = the 4 numbers in the frame; each block moves it by its first 4 action dims."""
    cfg = types.SimpleNamespace(context=3)

    def encode(self, x):
        return x.float()

    def action_encoder(self, acts):
        return acts[..., :D]

    def rollout(self, emb, act_emb, steps):
        start = emb.size(1)-1
        return emb[:, -1:]+act_emb[:, start:start+steps].cumsum(1)


class ToyPolicy:
    cfg = types.SimpleNamespace(context=1, horizon=16)

    def sample(self, z, steps, n_steps, lag, generator):
        return .1*torch.randn(len(z), steps, A, generator=generator)


def make_agent(**overrides):
    agent = MPPIPlanningAgent.__new__(MPPIPlanningAgent)
    cfg = dict(device='cpu', _device_type='cpu', encoder=ToyEncoder(), policy=ToyPolicy(),
               a_mean=np.zeros(A, np.float32), a_std=np.ones(A, np.float32),
               z_mean=torch.zeros(D), z_std=torch.ones(D), generate=16, execute=1, n_steps=10, lag=0,
               candidates=16, tau=.25, samples=32, iters=2, sigma=.3, sigma_decay=.5, lam=.1, smooth=4,
               beta=0., w_traj=0., w_next=0., select='mean', warm_start=True,
               generator=torch.Generator().manual_seed(0), goals=None)
    cfg.update(overrides)
    for k, v in cfg.items():
        setattr(agent, k, v)
    agent._autocast = contextlib.nullcontext
    agent._set_bounds()
    return agent


GOALS = np.array([[2., -1., .5, 1.], [3., 0., 0., 2.]], np.float32)
INIT = np.zeros(D, np.float32)


class MPPIAgentTests(unittest.TestCase):
    def test_step_returns_one_clipped_block(self):
        agent = make_agent()
        agent.reset(GOALS, INIT, seed=1)
        block = agent.step(INIT)
        self.assertEqual(block.shape, (STRIDE, RAW_ACTION_DIM))
        self.assertEqual(block.dtype, np.float32)
        self.assertTrue(np.all(np.abs(block) <= 1))
        self.assertEqual(tuple(agent.plan.shape), (16, A))
        self.assertEqual(len(agent.executed), 1)

    def test_same_seed_gives_identical_actions(self):
        runs = []
        for _ in range(2):
            agent = make_agent()
            agent.reset(GOALS, INIT, seed=100038)
            runs.append(np.stack([agent.step(INIT+.1*k) for k in range(4)]))
        np.testing.assert_array_equal(*runs)

    def test_weights_are_normalized_and_sharpen_with_small_lambda(self):
        agent = make_agent()
        cost = torch.tensor([3., 1., 2., 5.])
        self.assertAlmostEqual(float(agent._weights(cost).sum()), 1., places=6)
        agent.lam = 1e-4
        self.assertGreater(float(agent._weights(cost)[1]), .999)

    def test_mppi_improves_on_best_policy_sample(self):
        for select in ('mean', 'best'):
            agent = make_agent(select=select)
            agent.reset(GOALS, INIT, seed=3)
            agent.frames = [torch.zeros(D)]
            prior = agent.policy.sample(torch.zeros(16, 1, D), 16, 10, 0, agent.generator)
            _, final = agent._cost(prior, prior)
            agent.plan_chunk(prior)
            self.assertLess(float(agent.last_distance), .5*float(final.min()), select)

    def test_noise_has_requested_scale(self):
        agent = make_agent(smooth=4)
        eps = agent._noise(2000, (16, A), .3)
        self.assertEqual(tuple(eps.shape), (2000, 16, A))
        self.assertAlmostEqual(float(eps.std()), .3, delta=.01)

    def test_candidates_are_clamped_to_raw_action_bounds(self):
        agent = make_agent(a_mean=np.full(A, .5, np.float32), a_std=np.full(A, .5, np.float32))
        torch.testing.assert_close(agent.u_lo, torch.full((A,), -3.))
        torch.testing.assert_close(agent.u_hi, torch.full((A,), 1.))

    def test_rejects_unknown_select(self):
        with mock.patch('assignment.training.planning.agent.GoalPlanningAgent.__init__', return_value=None):
            with self.assertRaises(ValueError):
                MPPIPlanningAgent('x.pt', 'cpu', select='median')

    def test_evaluator_accepts_mppi_and_requires_goals(self):
        from assignment.training.planning import evaluate
        self.assertIn('mppi', evaluate.GOAL_KINDS)
        with mock.patch.object(sys, 'argv', ['evaluate', 'x.pt', '--kind', 'mppi']), \
                mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            evaluate.main()


if __name__ == '__main__':
    unittest.main()
