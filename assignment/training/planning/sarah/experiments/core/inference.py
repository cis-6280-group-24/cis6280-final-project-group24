"""Use the baseline's actual sample call; keep its dtype, context, and clipping."""
from contextlib import contextmanager
import numpy as np


@contextmanager
def capture_sampling(agent):
    original = agent.policy.sample
    had_instance_method = "sample" in agent.policy.__dict__
    captured = {}
    def sample(z, *args, **kwargs):
        captured["policy_context"] = z[0].detach().cpu().numpy().copy()
        blocks = original(z, *args, **kwargs)
        captured["chunks"] = blocks.detach().cpu().numpy().copy()
        return blocks
    agent.policy.sample = sample
    try:
        yield captured
    finally:
        if had_instance_method:
            agent.policy.sample = original
        else:
            del agent.policy.sample


def raw_actions(chunks, mean, std):
    chunks = np.asarray(chunks)
    if chunks.ndim != 3 or chunks.shape[-1] != 125 or chunks.dtype != np.float32:
        raise ValueError("Expected baseline float32 candidate blocks (N,H,125)")
    return np.clip(chunks*np.asarray(std, np.float32)+np.asarray(mean, np.float32),
                   -1, 1).reshape(*chunks.shape[:2], 5, 25)


def predict(agent, context, past, chunks):
    import torch
    if len(past) != len(context)-1:
        raise ValueError("C context observations need exactly C-1 preceding action blocks")
    n, h = chunks.shape[:2]
    ctx = torch.as_tensor(context, device=agent.device)
    blocks = torch.as_tensor(chunks, device=agent.device)
    prev = torch.as_tensor(past, device=agent.device)
    acts = torch.cat([prev[None].expand(n, -1, -1), blocks], 1) if len(prev) else blocks
    with torch.no_grad(), agent._autocast():
        out = agent.encoder.rollout(ctx[None].expand(n, -1, -1),
                                    agent.encoder.action_encoder(acts), h)
    return out.float().cpu().numpy()


def goal_distances(agent, predicted, goal):
    """Preserve the baseline GPU float32 reduction, including its argmin tie order."""
    import torch
    with torch.no_grad():
        pred = torch.as_tensor(predicted, device=agent.device)
        target = torch.as_tensor(goal, device=agent.device)
        return (pred[:, -1].float()-target).square().sum(-1).cpu().numpy()
