"""Sequential visual-subgoal scoring; no extra proposals or world-model rollouts."""
import torch
from .agent import GoalPlanningAgent


def sequential_selection(pred, goals, gap, index, tau):
    """Return (winner, arrival mask, normalized positive post-arrival progress).

    Lexicographic order: arrival, positive next-goal progress, negative terminal
    current-goal distance, negative candidate index. Final goal has zero progress.
    Invalid trajectories are excluded; all-invalid batches raise explicitly.
    """
    pred = pred.float()
    if pred.ndim != 3 or min(pred.shape) == 0:
        raise ValueError('expected nonempty [candidate, time, latent] predictions')
    d = (pred-goals[index]).square().sum(-1)
    valid = torch.isfinite(pred).all(dim=(1, 2)) & torch.isfinite(d).all(1)
    hit = d < tau*gap[index]
    arrival = hit.any(1)
    first = hit.to(torch.int64).argmax(1)
    progress = torch.zeros_like(d[:, 0])
    if index+1 < len(goals):
        dn = (pred-goals[index+1]).square().sum(-1)
        valid &= torch.isfinite(dn).all(1)
        later = torch.arange(pred.shape[1], device=pred.device)[None] > first[:, None]
        after = dn.masked_fill(~later, float('inf')).min(1).values
        at = dn.gather(1, first[:, None]).squeeze(1)
        scale = gap[index+1].clamp_min(torch.finfo(pred.dtype).eps)
        progress = torch.where(arrival & later.any(1), (at-after).clamp_min(0)/scale, 0.)
    if not bool(valid.any()):
        raise ValueError('all candidate predicted trajectories are nonfinite')
    terminal = d[:, -1].masked_fill(~valid, float('inf'))
    eligible = valid & arrival if bool((valid & arrival).any()) else valid
    best_progress = progress.masked_fill(~eligible, -float('inf')).max()
    eligible &= progress == best_progress
    winner = int(terminal.masked_fill(~eligible, float('inf')).argmin())
    return winner, arrival & valid, progress


class SequentialSubgoalPlanningAgent(GoalPlanningAgent):
    """Preserves sampling, rollout, execution, and real-observation goal_index()."""

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.selection_count = self.selection_changes = self.arrival_batches = 0

    def select_candidate(self, pred):
        best, arrivals, _ = sequential_selection(pred, self.goals, self.gap, self.index, self.tau)
        self.selection_count += 1
        self.selection_changes += best != int(self.last_distance.argmin())
        self.arrival_batches += bool(arrivals.any())
        return best
