"""CPU tests for EliteNoiseRefinementAgent (no checkpoints). Run:
python -m unittest assignment.training.planning.sarah.experiments.noise_refinement.test_refinement -v"""
import contextlib
import hashlib
import math
import types
import unittest
from unittest import mock

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.elite_noise import EliteNoiseRefinementAgent
from assignment.training.training.policy import DFPolicy, PolicyConfig

D, A, H = 4, STRIDE*RAW_ACTION_DIM, 4


class ToyEncoder(torch.nn.Module):
    """Deterministic stand-in world model: predicted terminal latent depends on the whole action chunk."""
    cfg = types.SimpleNamespace(context=1)

    def action_encoder(self, acts):
        return acts

    def rollout(self, frames, acts, generate):
        last = frames[:, -1]+acts[:, :, :D].mean(1)+.1*acts[:, :, D:2*D].square().mean(1)
        return last[:, None, :].expand(-1, generate, -1)


def policy():
    torch.manual_seed(0)
    return DFPolicy(PolicyConfig(latent_dim=D, context=1, horizon=H, dim=32, depth=1, heads=2, mlp=64)).eval()


def make(seed=0, **kw):
    a = EliteNoiseRefinementAgent.__new__(EliteNoiseRefinementAgent)
    cfg = dict(device='cpu', _device_type='cpu', policy=policy(), encoder=ToyEncoder(), a_mean=np.zeros(A, np.float32),
               a_std=np.ones(A, np.float32), z_mean=torch.zeros(D), z_std=torch.ones(D), generate=H, execute=1,
               n_steps=10, lag=0, candidates=16, elites=4, per_elite=4, sigma=.3, debug=True, diag=[],
               generator=torch.Generator().manual_seed(seed), frames=[torch.zeros(D)], executed=[],
               control_extra=0, control_generator=torch.Generator().manual_seed(seed+7919))
    cfg.update(kw)
    for k, v in cfg.items():
        setattr(a, k, v)
    a._autocast = contextlib.nullcontext
    return a


CTX, GOAL = torch.randn(1, 1, D, generator=torch.Generator().manual_seed(1)), torch.ones(D)


def digest(m):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()


class Tests(unittest.TestCase):
    def test_candidate_counts_and_indices(self):
        chunks, best, info = make().plan(CTX, GOAL)
        self.assertEqual(chunks.shape, (32, H, A))
        self.assertEqual((info['n_initial'], info['n_refined']), (16, 16))
        self.assertTrue(0 <= best < 32)
        self.assertEqual(len(info['costs']), 32)

    def test_elites_are_the_lowest_baseline_cost_initial_samples(self):
        a = make()
        _, _, info = a.plan(CTX, GOAL)
        cost0 = a._cost(a.decode(CTX.expand(16, -1, -1), info['noise0']), GOAL)
        self.assertEqual(sorted(info['elite_idx']), sorted(cost0.argsort()[:4].tolist()))

    def test_refinement_is_around_each_elite_not_their_average(self):
        a = make()
        _, _, info = a.plan(CTX, GOAL)
        n0, n1, el = info['noise0'], info['noise1'], info['elite_idx_t']
        s = math.sqrt(1-a.sigma**2)
        for j in range(16):
            parent = el[j//4]
            resid = (n1[j]-s*n0[parent]).std()
            self.assertAlmostEqual(float(resid), a.sigma, delta=.06)
            for other in el.tolist():
                if other != int(parent):
                    self.assertLess(float((n1[j]-s*n0[parent]).norm()), float((n1[j]-s*n0[other]).norm()))
            self.assertGreater(float((n1[j]-s*n0[el].mean(0)).norm()), float((n1[j]-s*n0[parent]).norm()))
        self.assertAlmostEqual(float(n1.std()), 1., delta=.1)      # variance preserved

    def test_every_candidate_is_a_decoded_policy_output_and_no_action_perturbation(self):
        a = make()
        chunks, best, info = a.plan(CTX, GOAL)
        noise = torch.cat([info['noise0'], info['noise1']])
        torch.testing.assert_close(chunks, a.decode(CTX.expand(32, -1, -1), noise))
        a.generator.manual_seed(0)  # initial 16 match the policy's own sampler for the same generator
        ref = a.policy.sample(CTX.expand(16, -1, -1), H, 10, 0, torch.Generator().manual_seed(0))
        torch.testing.assert_close(chunks[:16], ref)

    def test_decode_matches_policy_sample_for_lag(self):
        for lag in (0, 1):
            a = make(lag=lag)
            noise = torch.randn(3, H, A, generator=torch.Generator().manual_seed(7))
            ref = a.policy.sample(CTX.expand(3, -1, -1), H, 10, lag, torch.Generator().manual_seed(7))
            torch.testing.assert_close(a.decode(CTX.expand(3, -1, -1), noise), ref)

    def test_originals_remain_eligible_and_final_score_not_worse(self):
        a = make()
        real = a._cost
        calls = {'n': 0}

        def worse_refined(chunks, goal):
            calls['n'] += 1
            c = real(chunks, goal)
            return c+100. if calls['n'] == 2 else c
        with mock.patch.object(a, '_cost', worse_refined):
            _, best, info = a.plan(CTX, GOAL)
        self.assertLess(best, 16)
        self.assertFalse(info['selected_refined'])
        for seed in range(6):
            _, best, info = make(seed).plan(CTX, GOAL)
            self.assertLessEqual(float(info['costs'][best]), info['best_initial'] + 1e-6)
            self.assertLessEqual(info['best_final'], info['best_initial'] + 1e-6)

    def test_scores_aligned_with_candidates(self):
        a = make()
        chunks, best, info = a.plan(CTX, GOAL)
        torch.testing.assert_close(info['costs'], a._cost(chunks, GOAL))
        self.assertEqual(best, int(info['costs'].argmin()))

    def test_weights_unchanged_and_reproducible(self):
        a = make()
        before = (digest(a.policy), digest(a.encoder))
        r1 = a.plan(CTX, GOAL)
        self.assertEqual(before, (digest(a.policy), digest(a.encoder)))
        r2 = make(0).plan(CTX, GOAL)
        torch.testing.assert_close(r1[0], r2[0])
        self.assertEqual(r1[1], r2[1])
        self.assertNotEqual(r1[2]['best_initial'], make(5).plan(CTX, GOAL)[2]['best_initial'])

    def test_disabled_refinement_is_exact_best_of_n_baseline(self):
        for kw in (dict(elites=0), dict(per_elite=0)):
            a = make(**kw)
            chunks, best, info = a.plan(CTX, GOAL)
            ref = a.policy.sample(CTX.expand(16, -1, -1), H, 10, 0, torch.Generator().manual_seed(0))
            torch.testing.assert_close(chunks, ref)
            cost = a._cost(ref, GOAL)
            self.assertEqual(best, int(cost.argmin()))
            self.assertEqual(len(chunks), 16)

    def test_control_diagnostic_never_changes_the_planner(self):
        r0 = make(3).plan(CTX, GOAL)
        a = make(3, control_extra=16)
        r1 = a.plan(CTX, GOAL)
        torch.testing.assert_close(r0[0], r1[0])           # identical candidates, selection and costs
        self.assertEqual(r0[1], r1[1])
        torch.testing.assert_close(r0[2]['costs'], r1[2]['costs'])
        info = r1[2]
        self.assertIn('best_extra_independent', info)
        self.assertLessEqual(info['best_independent32'], info['best_initial'])
        self.assertEqual(info['best_independent32'], min(info['best_initial'], info['best_extra_independent']))
        self.assertIsInstance(info['refinement_beats_independent32'], bool)
        # main generator state is the same with and without the diagnostic
        self.assertTrue(torch.equal(make(3).generator.get_state(), make(3).generator.get_state()))
        b = make(3)
        b.plan(CTX, GOAL)
        self.assertTrue(torch.equal(a.generator.get_state(), b.generator.get_state()))

    def test_invalid_sigma_rejected(self):
        with mock.patch('assignment.training.planning.agent.GoalPlanningAgent.__init__', return_value=None):
            for s in (0., 1., 1.5):
                with self.assertRaises(ValueError):
                    EliteNoiseRefinementAgent('x.pt', 'cpu', sigma=s)

    def test_nonfinite_scores_cannot_be_selected(self):
        a = make()
        real = a._cost

        def nan_first(chunks, goal):
            c = real(chunks, goal)
            c[0] = float('nan')
            return c
        with mock.patch.object(a, '_cost', nan_first):
            _, best, info = a.plan(CTX, GOAL)
        self.assertNotEqual(best, 0)
        self.assertGreaterEqual(info['nonfinite'], 1)


if __name__ == '__main__':
    unittest.main()
