"""Synthetic scoring tests and unchanged baseline execution regression."""
import contextlib
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.sequential import SequentialSubgoalPlanningAgent, sequential_selection


class SequentialTests(unittest.TestCase):
    def choose(self, paths, goals=(0., 10.), gap=(4., 100.), index=0):
        return sequential_selection(torch.tensor(paths)[:, :, None], torch.tensor(goals)[:, None],
                                    torch.tensor(gap), index, .25)[0]

    def test_arrival_beats_future_only(self):
        self.assertEqual(self.choose([[0., 5., 9.], [2., 8., 10.]]), 0)

    def test_post_arrival_progress(self):
        self.assertEqual(self.choose([[0., 3., 4.], [2., 0., 8.]]), 1)

    def test_prearrival_progress_not_rewarded(self):
        self.assertEqual(self.choose([[10., 0., 0.], [0., 2., 3.]]), 1)

    def test_no_arrival_uses_terminal(self):
        self.assertEqual(self.choose([[2., 9.], [5., 3.]]), 1)

    def test_final_goal_prefers_arrival_then_terminal(self):
        self.assertEqual(self.choose([[10., 18.], [4., 4.]], index=1), 0)
        self.assertEqual(self.choose([[10., 11.], [10., 10.]], index=1), 1)

    def test_last_step_arrival_has_zero_progress(self):
        self.assertEqual(self.choose([[9., 0.], [0., 2.]]), 1)

    def test_strict_threshold_and_zero_gap(self):
        self.assertEqual(self.choose([[1., 1.], [0., 4.]]), 1)
        self.assertEqual(self.choose([[0., 4.], [2., 1.]], gap=(0., 100.)), 1)

    def test_nonfinite_excluded_and_all_invalid_raises(self):
        self.assertEqual(self.choose([[float('nan'), 0.], [2., 3.]]), 1)
        with self.assertRaisesRegex(ValueError, 'all candidate'):
            self.choose([[float('inf'), 0.], [float('nan'), 1.]])

    def test_single_step_and_ties(self):
        self.assertEqual(self.choose([[0.], [0.]]), 0)

    def test_predicted_arrival_does_not_advance_real_index(self):
        agent = SequentialSubgoalPlanningAgent.__new__(SequentialSubgoalPlanningAgent)
        agent.reset()
        agent.goals = torch.tensor([[0.], [10.]])
        agent.gap = torch.tensor([4., 100.]); agent.tau = .25
        pred = torch.tensor([[[0.], [9.]], [[2.], [2.]]])
        agent.last_distance = pred[:, -1, 0].square()
        self.assertEqual(agent.select_candidate(pred), 0)
        self.assertEqual(agent.index, 0)
        self.assertEqual(agent.selection_changes, 1)
        self.assertEqual(agent.goal_index(torch.tensor([0.])), 1)
        agent.reset(); self.assertEqual(agent.selection_count, 0)

    def test_real_satisfied_goals_use_inherited_progression(self):
        a = SequentialSubgoalPlanningAgent.__new__(SequentialSubgoalPlanningAgent)
        a.reset(); a.goals = torch.tensor([[0.], [10.], [20.]])
        a.gap = torch.tensor([4., 100., 100.]); a.tau = .25
        self.assertIs(SequentialSubgoalPlanningAgent.goal_index, GoalPlanningAgent.goal_index)
        self.assertEqual(a.goal_index(torch.tensor([0.])), 1)
        self.assertEqual(a.goal_index(torch.tensor([10.])), 2)
        self.assertEqual(a.goal_index(torch.tensor([20.])), 2)

    def test_progress_normalization_and_last_step(self):
        pred = torch.tensor([[[0.], [5.]], [[9.], [0.]]])
        winner, hits, progress = sequential_selection(pred, torch.tensor([[0.], [10.]]),
                                                      torch.tensor([4., 100.]), 0, .25)
        self.assertEqual(winner, 0)
        torch.testing.assert_close(progress, torch.tensor([.75, 0.]))
        self.assertEqual(hits.tolist(), [True, True])

    def test_baseline_terminal_score(self):
        agent = GoalPlanningAgent.__new__(GoalPlanningAgent)
        agent.last_distance = torch.tensor([9., 1., 1.])
        self.assertEqual(agent.select_candidate(None), 1)

    def test_step_samples_and_rolls_once_preserves_execution(self):
        # Same mock inputs for both agents: only selection differs.
        from unittest.mock import Mock
        for cls, expected in [(GoalPlanningAgent, .2), (SequentialSubgoalPlanningAgent, .1)]:
            a = cls.__new__(cls); a.reset()
            a.goals = torch.tensor([[0.], [10.]]); a.gap = torch.tensor([4., 100.]); a.tau = .25
            a._encode = lambda frames: torch.tensor([[3.]])
            a.z_mean = 0.; a.z_std = 1.; a.device = 'cpu'
            a.a_mean = np.zeros(125); a.a_std = np.ones(125)
            a.candidates = 2; a.generate = 2; a.execute = 1; a.n_steps = 10; a.lag = 0; a.generator = None
            a._autocast = contextlib.nullcontext
            blocks = torch.stack([torch.full((2,125), .1), torch.full((2,125), .2)])
            a.policy = SimpleNamespace(cfg=SimpleNamespace(context=1), sample=Mock(return_value=blocks))
            a.encoder = SimpleNamespace(cfg=SimpleNamespace(context=3), action_encoder=lambda x:x,
                rollout=Mock(return_value=torch.tensor([[[0.], [9.]], [[2.], [2.]]])))
            np.testing.assert_allclose(a.step(np.zeros((1,1,1))), expected)
            a.policy.sample.assert_called_once(); a.encoder.rollout.assert_called_once()
            self.assertEqual(a.index, 0)
            self.assertEqual(len(a.executed), 1)


if __name__ == '__main__':
    unittest.main()
