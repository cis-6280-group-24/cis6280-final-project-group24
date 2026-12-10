"""Elite-guided noise-space refinement planner (experimental subclass; baseline files are untouched).

Per replanning decision (all models frozen; every candidate is a decoded output of the pretrained diffusion policy):
  Stage 1  draw n=16 independent Gaussian noises eps_i (the policy's own noise distribution), decode them with the
           unchanged solver, score each with the baseline objective J_i = ||z_hat_i(H) - g_m||^2.
  Stage 2  keep the `elites` (4) lowest-cost noises. For every elite e_k draw `per_elite` (4) variance-preserving
           perturbations   eps' = sqrt(1 - sigma^2) * e_k + sigma * eta,   eta ~ N(0, I),   sigma = 0.3,
           decode them with the same solver and score them with the same objective. Elites are NOT averaged,
           and decoded actions are never perturbed.
  Stage 3  select the lowest-cost candidate among all n + elites*per_elite candidates, execute only its first block,
           replan (identical execution logic to GoalPlanningAgent).
This is elite-centred local resampling, not Gaussian-fitting CEM and not MPPI. With elites=0 (or per_elite=0) it is
exactly best-of-n selection, i.e. the baseline.
"""
import contextlib
import math

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class EliteNoiseRefinementAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, elites=4, per_elite=4, sigma=.3,
                 control_extra=0, **kwargs):
        super().__init__(policy_path, device, candidates=candidates, tau=tau, **kwargs)
        # Diagnostic only: score `control_extra` additional INDEPENDENT samples (separate RNG stream) at each decision
        # to measure what independent-32 would have found. Never used for selection; never touches the main generator.
        self.control_extra = int(control_extra)
        if candidates < 2:
            raise ValueError('need at least 2 candidates')
        if not 0 < sigma < 1:
            raise ValueError('sigma must be in (0, 1) for the variance-preserving perturbation')
        if not 0 <= elites <= candidates or per_elite < 0:
            raise ValueError('invalid elite configuration')
        self.elites, self.per_elite, self.sigma = int(elites), int(per_elite), float(sigma)
        self.debug = False
        self.diag = []

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self.diag = []
        self.control_generator = torch.Generator(self.device).manual_seed((0 if seed is None else int(seed))+7919)
        super().reset(goal_frames, init_frame, seed)

    @torch.no_grad()
    def decode(self, z, x0):
        """Policy chunk for supplied start noise x0 (N, H, D): the solver loop of DFPolicy.sample with the
        initial noise supplied instead of drawn. Identical arithmetic otherwise (tested against policy.sample)."""
        h, lag, n_steps = x0.shape[1], self.lag, self.n_steps
        x = x0.clone()*getattr(self, 'noise_scale', 1.)
        offset = torch.arange(h, device=z.device)*lag
        for s in range(n_steps+(h-1)*lag):
            t_now = (1-(s-offset)/n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/n_steps).clamp(0, 1)
            if not (t_now > t_next).any():
                continue
            v = self.policy(z, x, t_now.expand(len(z), h)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x

    @torch.no_grad()
    def _cost(self, chunks, goal):
        """Baseline objective, computed exactly as GoalPlanningAgent.step does."""
        n = len(chunks)
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), chunks], 1) if past else chunks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        return (pred[:, -1].float()-goal).square().sum(-1)

    @staticmethod
    def _finite(cost):
        return torch.where(torch.isfinite(cost), cost, torch.full_like(cost, float('inf')))

    @torch.no_grad()
    def plan(self, ctx, goal):
        """ctx: (1, C, latent) normalized policy context. Returns (chunks (M,H,D), best index, diagnostics)."""
        n, h, d = self.candidates, self.generate, self.policy.cfg.action_dim
        z = ctx.expand(n, -1, -1)
        noise0 = torch.randn(n, h, d, device=self.device, generator=self.generator)
        chunks0 = self.decode(z, noise0)
        cost0 = self._cost(chunks0, goal)
        sel0 = self._finite(cost0)
        info = dict(best_initial=float(sel0.min()), n_initial=n, n_refined=0, nonfinite=int((~torch.isfinite(cost0)).sum()))
        if getattr(self, 'control_extra', 0) > 0:
            ne = self.control_extra
            noise_x = torch.randn(ne, h, d, device=self.device, generator=self.control_generator)
            cost_x = self._finite(self._cost(self.decode(ctx.expand(ne, -1, -1), noise_x), goal))
            info['best_extra_independent'] = float(cost_x.min())
            info['best_independent32'] = min(info['best_initial'], info['best_extra_independent'])
        if self.elites == 0 or self.per_elite == 0:
            best = int(sel0.argmin())
            info.update(best_refined=None, best_final=float(sel0[best]), selected_refined=False)
            if self.debug:
                info.update(noise0=noise0, chunks=chunks0, costs=cost0)
            return chunks0, best, info
        elite_idx = sel0.argsort()[:self.elites]
        parents = noise0[elite_idx].repeat_interleave(self.per_elite, 0)          # (elites*per_elite, H, D)
        eta = torch.randn(parents.shape, device=self.device, generator=self.generator)
        noise1 = math.sqrt(1-self.sigma**2)*parents+self.sigma*eta
        chunks1 = self.decode(ctx.expand(len(noise1), -1, -1), noise1)
        cost1 = self._cost(chunks1, goal)
        chunks, cost = torch.cat([chunks0, chunks1]), torch.cat([cost0, cost1])
        sel = self._finite(cost)
        best = int(sel.argmin())
        parent_chunks = chunks0[elite_idx].repeat_interleave(self.per_elite, 0)
        flat0 = chunks0.flatten(1)
        spread = torch.cdist(flat0, flat0)[~torch.eye(n, dtype=torch.bool, device=flat0.device)].mean()/math.sqrt(flat0.shape[1])
        info.update(
            n_refined=len(noise1), best_refined=float(self._finite(cost1).min()), best_final=float(sel[best]),
            selected_refined=bool(best >= n), refinement_beats_all_initial=bool(self._finite(cost1).min() < sel0.min()),
            noise_rel_delta=float((noise1-parents).flatten(1).norm(dim=1).div(parents.flatten(1).norm(dim=1)).mean()),
            action_rms_to_parent=float((chunks1-parent_chunks).square().mean((1, 2)).sqrt().mean()),
            action_rms_independent_spread=float(spread),
            nonfinite=int((~torch.isfinite(cost)).sum()), elite_idx=[int(i) for i in elite_idx])
        if 'best_independent32' in info:
            info['refinement_beats_independent32'] = bool(info['best_refined'] < info['best_independent32'])
        if self.debug:
            info.update(noise0=noise0, noise1=noise1, parents=parents, elite_idx_t=elite_idx, chunks=chunks, costs=cost)
        return chunks, best, info

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            blocks, best, info = self.plan(torch.stack(pctx)[None], goal)
            self.last_info = info
            self.diag.append({k: v for k, v in info.items() if not torch.is_tensor(v)})
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
