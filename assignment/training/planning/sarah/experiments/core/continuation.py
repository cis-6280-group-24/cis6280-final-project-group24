"""Reusable simulator evaluation with an observation-only baseline continuation.

The simulator layer accepts externally supplied raw candidates. Candidate generation,
scores and selected indices are deliberately outside this layer.
"""
from collections import deque
import hashlib
import time
import numpy as np
from assignment.training.planning.sarah.experiments.core.replay import Snapshot, current_tower, tile


def continuation_seed(meta, seed=20261112):
    """Common random numbers within a state; independent of candidate index/order."""
    text = f"continuation-v1/{seed}/{meta['scene']}/{meta['sample_seed']}/{meta['step']}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") % (2**63-1)


def encode_frames(agent, frames):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(agent.device)[:, None]
    with torch.no_grad(), agent._autocast():
        return agent.encoder.encode(x)[:, 0].float().cpu().numpy()


class PolicyContinuation:
    """Adapter around the unchanged LatentPolicyAgent, not a new planner."""
    def __init__(self, agent):
        self.agent = agent
        if agent.execute != 1:
            raise ValueError("Continuation requires one executed block per observation")
        self.context = agent.policy.cfg.context

    def start(self, previous_latents, seed):
        import torch
        self.agent.reset(seed=seed)
        keep = self.context-1
        if len(previous_latents) < keep:
            raise ValueError("Insufficient real observation history at continuation boundary")
        # step(current_frame) appends the endpoint observation itself. Do not
        # preinsert that endpoint or the history would be shifted/duplicated.
        self.agent.history = [
            (torch.as_tensor(z,device=self.agent.device)-self.agent.z_mean)/self.agent.z_std
            for z in (previous_latents[-keep:] if keep else [])
        ]

    def step(self, frame):
        return self.agent.step(frame)


def evaluate_action_set(sim, raw, controller, windows, seed, initial_latents, encode,
                        order=None, progress=None):
    """Execute each candidate ONCE to max(windows), with nested outcome snapshots.

    raw: float32 (N,H,5,25) clipped actions. H=16 in actual experiments.
    windows: total simulation seconds, including the original H blocks.
    initial_latents: consecutive real observations ending at the initial state.
    controller.start(previous_latents, seed) receives history BEFORE the current
    endpoint. controller.step receives current RGB, never privileged state.
    """
    raw = np.asarray(raw)
    if raw.dtype != np.float32 or raw.ndim != 4 or raw.shape[2:] != (5,25):
        raise ValueError("Expected float32 raw actions (N,H,5,25)")
    if not np.isfinite(raw).all() or (np.abs(raw)>1).any():
        raise ValueError("Raw actions must be finite and clipped to [-1,1]")
    n,h = raw.shape[:2]
    if n < 1 or h < 1:
        raise ValueError("Empty candidate set")
    windows = sorted(set(float(w) for w in windows))
    original_steps = h*5
    endpoints = {int(round(w*10)):w for w in windows}
    if not windows or any(abs(w*10-round(w*10))>1e-8 or round(w*10)%5 for w in windows):
        raise ValueError("Windows must end on five-control-step block boundaries")
    if min(endpoints)<original_steps or original_steps not in endpoints:
        raise ValueError("Include the original candidate horizon; cannot truncate candidates")
    max_steps = max(endpoints)
    if sim.status!="running" or sim.elapsed_steps+max_steps>sim.max_steps:
        raise ValueError("Not enough simulator time for the entire requested window")
    order = list(range(n)) if order is None else list(order)
    if sorted(order)!=list(range(n)):
        raise ValueError("Candidate order must be a permutation")
    if len(initial_latents)+h-1 < controller.context-1:
        raise ValueError("Insufficient observation history for continuation")
    snap=Snapshot(sim)
    counts=np.empty((n,max_steps+1),np.int16)
    heights=np.empty((n,max_steps+1),np.float64)
    retained=np.empty_like(counts)
    later_actions=np.empty((n,max_steps-original_steps,25),np.float32)
    actual=[None]*n
    initial_members=current_tower(sim)[2]
    cumulative_seconds={w:0. for w in windows}
    try:
        for candidate in order:
            started=time.perf_counter()
            snap.restore(sim)
            observed=deque([np.asarray(z).copy() for z in initial_latents],
                           maxlen=max(controller.context,2))
            latents=[]
            count,height,members=current_tower(sim)
            counts[candidate,0],heights[candidate,0]=count,height
            retained[candidate,0]=np.sum(initial_members & members)
            for b in range(max_steps//5):
                if b<h:
                    block=raw[candidate,b]
                else:
                    if b==h:
                        controller.start(list(observed)[:-1],seed)
                    block=controller.step(frame)
                    if block.shape!=(5,25) or block.dtype!=np.float32:
                        raise ValueError("Continuation must return baseline float32 (5,25) blocks")
                    later_actions[candidate,(b-h)*5:(b-h+1)*5]=block
                for k,action in enumerate(block):
                    sim.step(action)
                    t=b*5+k+1
                    count,height,members=current_tower(sim)
                    counts[candidate,t],heights[candidate,t]=count,height
                    retained[candidate,t]=np.sum(initial_members & members)
                if b<h or b<max_steps//5-1:
                    frame=tile(sim)
                if b<h:
                    z=np.asarray(encode(frame[None]))[0]
                    latents.append(z)
                    observed.append(z)
                # Continuation step() maintains its own real observation history.
                if t in endpoints:
                    cumulative_seconds[endpoints[t]]+=time.perf_counter()-started
            actual[candidate]=np.stack(latents)
            if progress is not None:
                progress(candidate)
    finally:
        snap.restore(sim)
    return dict(actual=np.stack(actual),counts=counts,heights=heights,retained=retained,
                continuation_actions=later_actions,cumulative_seconds=cumulative_seconds)
