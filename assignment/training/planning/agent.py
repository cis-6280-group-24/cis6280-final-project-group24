"""Closed-loop policy agent and goal-conditioned planning agent."""
import contextlib
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.policy import load_policy


class LatentPolicyAgent:
    """Closed-loop controller that samples action chunks from the diffusion-forcing policy.

    Call step(frame) at every block boundary (every STRIDE=5 control steps) with the tiled
    (128, 256, 3) uint8 RGB frame; returns the (STRIDE, 25) float32 raw actions in [-1, 1]
    for that block.
    """

    def __init__(self, policy_path, device='cuda', generate=None, execute=1, n_steps=10, lag=0, seed=0,
                 world_model=None, policy_amp=False, noise_scale=1.):
        from assignment.training.training.jepa import load_model
        self.policy, info = load_policy(policy_path, device)
        wm_path = Path(world_model or info['encoder'])
        if not wm_path.exists():
            raise FileNotFoundError(
                f"World-model checkpoint not found at '{wm_path}'. Pass world_model='path/to/model.pt' "
                f"or set ckpt['info']['encoder'] in '{policy_path}' to your local world-model file."
            )
        self.encoder, _ = load_model(wm_path, device)
        self.device, self.info = str(device), info
        self._device_type = torch.device(device).type
        self._amp_dtype = amp_dtype()
        self.generate = generate or self.policy.cfg.horizon
        self.execute, self.n_steps, self.lag = execute, n_steps, lag
        self.policy_amp = bool(policy_amp)  # run policy sampling under the world model's autocast
        self.noise_scale = float(noise_scale)  # scale of the policy sampler's initial noise (1 = standard)
        if not 1 <= execute <= self.generate <= self.policy.cfg.horizon:
            raise ValueError('need 1 <= execute <= generate <= horizon')
        self.z_mean = torch.tensor(info['z_mean'], device=device)
        self.z_std = torch.tensor(info['z_std'], device=device)
        self.a_mean = np.asarray(info['action_mean'], np.float32)
        self.a_std = np.asarray(info['action_std'], np.float32)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.reset()

    def _autocast(self):
        if self._device_type == 'cuda':
            return torch.autocast('cuda', self._amp_dtype)
        return contextlib.nullcontext()

    def _policy_context(self):
        return self._autocast() if getattr(self, 'policy_amp', False) else contextlib.nullcontext()

    def _policy_sample(self, z):
        """Sample `generate` action blocks for each row of z (B, C, D); fp32 output."""
        with self._policy_context():
            scale = getattr(self, 'noise_scale', 1.)
            extra = {} if scale == 1 else dict(noise_scale=scale)
            return self.policy.sample(z, self.generate, self.n_steps, self.lag, self.generator, **extra).float()

    def reset(self, seed=None):
        """Start an episode. Passing a seed (e.g. the scene seed) makes the episode's samples
        independent of which episodes this agent ran before."""
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.history, self.queue = [], []

    @torch.no_grad()
    def step(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            blocks = self._policy_sample(torch.stack(ctx)[None])[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        return self.queue.pop(0)


class GoalPlanningAgent(LatentPolicyAgent):
    """Test-time planner that scores candidate policy chunks with the latent world model.

    At each replanning step:
      1. Encode the current tiled RGB frame I_k into a latent z_k in R^192 and advance the
         subgoal index m whenever ||z_k - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2.
      2. Draw `candidates` chunks of `generate` action blocks from the policy.
      3. Roll each candidate chunk forward in the world model from the last C<=3 real frame
         latents (and the action blocks executed between them) to predict latents z_hat.
      4. Execute the first `execute` blocks of the candidate whose final predicted latent
         z_hat_{k+generate} is closest in squared L2 distance to the active subgoal g_m.

    Goals are an ordered subgoal sequence; the index advances monotonically
    while ||z - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2, with g_{-1} the latent of init_frame.
    Call reset(goal_frames, init_frame, seed) per episode and step(frame) every STRIDE steps.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)

    def goal_index(self, z):
        while self.index < len(self.goals)-1 and \
                (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
            self.index += 1
        return self.index

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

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
            n = self.candidates
            blocks = self._policy_sample(torch.stack(pctx)[None].expand(n, -1, -1))
            best = 0
            if n > 1:
                # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
                # and the current frame with the n candidate chunks of length `generate`.
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = (pred[:, -1].float()-goal).square().sum(-1)
                best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block


class MPPIPlanningAgent(GoalPlanningAgent):
    """MPPI refinement of policy action chunks, scored by the latent world model.

    Decision variable: the normalized chunk U in R^{H x 125} (H = `generate` blocks). At each
    replanning step:
      1. Sample `candidates` chunks from the policy (the prior) and, if `warm_start`, shift the
         previous plan by `execute` blocks (tail padded from the best policy sample).
      2. For `iters` iterations, perturb the nominal with `samples` temporally smoothed Gaussian
         noises (std `sigma`, multiplied by `sigma_decay` each iteration), clamp to the
         normalized image of raw [-1, 1], score every candidate with the world model, and set
         the nominal to the softmax(-c / lam)-weighted mean (costs standardized per iteration).
      3. Execute the first `execute` blocks of the final nominal (`select='mean'`) or of the
         lowest-cost chunk evaluated in this step (`select='best'`).

    Cost, in units of the active subgoal gap ||g_m - g_{m-1}||^2 so that weights are scale-free:
        (||z_H - g_m||^2 + w_traj * mean_h ||z_h - g_m||^2 + w_next * ||z_H - g_{m+1}||^2) / gap_m
        + beta * min_p mean((U - U_p)^2)
    where U_p are this step's policy samples (keeps chunks near the policy's distribution, on
    which the world-model predictor was finetuned).
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, samples=32, iters=2, sigma=.3,
                 sigma_decay=.5, lam=.1, smooth=4, beta=.1, w_traj=0., w_next=0., select='mean',
                 warm_start=True, **kwargs):
        super().__init__(policy_path, device, candidates=candidates, tau=tau, **kwargs)
        if select not in ('mean', 'best'):
            raise ValueError("select must be 'mean' or 'best'")
        self.samples, self.iters, self.sigma, self.sigma_decay = int(samples), int(iters), sigma, sigma_decay
        self.lam, self.smooth, self.beta, self.w_traj, self.w_next = lam, max(1, int(smooth)), beta, w_traj, w_next
        self.select, self.warm_start = select, bool(warm_start)
        self._set_bounds()

    def _set_bounds(self):
        mean = torch.as_tensor(self.a_mean, dtype=torch.float32, device=self.device)
        std = torch.as_tensor(self.a_std, dtype=torch.float32, device=self.device)
        self.u_lo, self.u_hi = (-1-mean)/std, (1-mean)/std

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.plan = None

    def _noise(self, n, shape, sigma):
        """(n, H, D) Gaussian noise, moving-averaged over `smooth` blocks, with std `sigma`."""
        h, d = shape
        w = self.smooth
        eps = torch.randn(n, h+w-1, d, device=self.device, generator=self.generator)
        if w > 1:
            eps = eps.unfold(1, w, 1).mean(-1)*w**.5
        return eps*sigma

    @torch.no_grad()
    def _cost(self, chunks, prior):
        """World-model cost of normalized chunks (N, H, D); returns (cost, final-latent distance)."""
        n = len(chunks)
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), chunks], 1) if past else chunks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), chunks.shape[1]).float()
        m = self.index
        goal = self.goals[m]
        final = (pred[:, -1]-goal).square().sum(-1)
        cost = final.clone()
        if self.w_traj:
            cost = cost+self.w_traj*(pred-goal).square().sum(-1).mean(-1)
        if self.w_next:
            nxt = self.goals[min(m+1, len(self.goals)-1)]
            cost = cost+self.w_next*(pred[:, -1]-nxt).square().sum(-1)
        cost = cost/self.gap[m].clamp_min(1e-6)
        if self.beta:
            dev = (chunks[:, None]-prior[None]).square().mean((-1, -2)).min(1).values
            cost = cost+self.beta*dev
        return cost, final

    def _weights(self, cost):
        c = cost-cost.min()
        c = c/c.std().clamp_min(1e-6) if len(c) > 1 else c
        return torch.softmax(-c/self.lam, 0)

    @torch.no_grad()
    def plan_chunk(self, prior):
        """MPPI over normalized chunks given policy samples `prior` (P, H, D); returns (H, D)."""
        h = prior.shape[1]
        cands = prior
        if self.warm_start and self.plan is not None and len(self.plan) == h:
            e = self.execute
            warm = torch.cat([self.plan[e:], prior[0, h-e:]]) if e < h else prior[0]
            cands = torch.cat([prior, warm[None]])
        cost, final = self._cost(cands, prior)
        i = int(cost.argmin())
        # The nominal starts at the cheapest of the policy samples and the shifted previous plan.
        best_u, best_c, best_d = cands[i], cost[i], final[i]
        nominal = best_u
        sigma = self.sigma
        for it in range(self.iters):
            batch = (nominal[None]+self._noise(self.samples, (h, prior.shape[2]), sigma)).clamp(self.u_lo, self.u_hi)
            batch = torch.cat([nominal[None], batch])
            c, d = self._cost(batch, prior)
            if it == 0:
                batch, c, d = torch.cat([cands, batch]), torch.cat([cost, c]), torch.cat([final, d])
            i = int(c.argmin())
            if c[i] < best_c:
                best_u, best_c, best_d = batch[i], c[i], d[i]
            nominal = (self._weights(c)[:, None, None]*batch).sum(0)
            sigma *= self.sigma_decay
        if self.select == 'best' or self.iters == 0:
            chosen, dist = best_u, best_d
        else:
            chosen = nominal
            _, d = self._cost(nominal[None], prior)
            dist = d[0]
        self.last_distance = dist
        self.plan = chosen
        return chosen

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            prior = self._policy_sample(torch.stack(pctx)[None].expand(self.candidates, -1, -1))
            chunk = self.plan_chunk(prior)
            raw = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM).astype(np.float32))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).float().to(self.device))
        return block


class NoiseMPPIAgent(MPPIPlanningAgent):
    """MPPI over the policy's initial noise, so every executed chunk is a real policy output.

    The diffusion-forcing sampler maps Gaussian noise x0 (H x 125) to a chunk with a
    deterministic Euler ODE (`DFPolicy.sample`), so the planner searches over x0:
      0. Decode `candidates` noises x0 ~ N(0, I) (= ordinary policy samples) and score them with
         the world model; the nominal is the lowest-cost noise.
      1. For `iters` iterations, draw `samples` noises x' = sqrt(1 - sigma^2) x_nom + sigma eps
         (each one is still exactly N(0, I)), decode and score them, take the softmax(-c / lam)
         weighted mean of the noises (costs standardized per iteration, iteration 1 also
         includes step 0's noises) and rescale it to the typical norm sqrt(H * 125).
      2. `select='min'` executes whichever of the decoded final nominal and the best chunk
         evaluated so far has the lower cost; 'mean' always executes the nominal; 'best' the best.
    The cost is MPPIPlanningAgent's world-model cost with beta = 0 (no action-space prior needed).
    Compute: candidates + iters * samples (+1 for 'mean'/'min') policy decodes per replan.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, samples=16, iters=1, sigma=.5,
                 sigma_decay=.5, lam=.1, select='min', **kwargs):
        if select not in ('mean', 'best', 'min'):
            raise ValueError("select must be 'mean', 'best' or 'min'")
        super().__init__(policy_path, device, candidates=candidates, samples=samples, iters=iters, sigma=sigma,
                         sigma_decay=sigma_decay, lam=lam, beta=0., warm_start=False, select='best', **kwargs)
        self.select = select

    @torch.no_grad()
    def decode(self, z, x0):
        """Policy chunk for start noise x0 (N, H, D) given context z (N, C, latent); the solver
        loop of DFPolicy.sample with the initial noise supplied instead of drawn."""
        x, h = x0.clone(), x0.shape[1]
        offset = torch.arange(h, device=x.device)*self.lag
        with self._policy_context():
            for s in range(self.n_steps+(h-1)*self.lag):
                t_now = (1-(s-offset)/self.n_steps).clamp(0, 1)
                t_next = (1-(s+1-offset)/self.n_steps).clamp(0, 1)
                if not (t_now > t_next).any():
                    continue
                v = self.policy(z, x, t_now.expand(len(z), h)).float()
                x = x+(t_next-t_now)[None, :, None]*v
        return x.float()

    @torch.no_grad()
    def plan_noise(self, z):
        """Returns the chosen normalized chunk (H, D) for policy context z (1, C, latent)."""
        h, d = self.generate, self.policy.cfg.action_dim
        norm = (h*d)**.5
        noise = torch.randn(self.candidates, h, d, device=self.device, generator=self.generator)
        chunks = self.decode(z.expand(len(noise), -1, -1), noise)
        cost, final = self._cost(chunks, chunks)
        i = int(cost.argmin())
        best = (chunks[i], cost[i], final[i])
        nominal, sigma = noise[i], self.sigma
        pool = (noise, cost)
        for _ in range(self.iters):
            eps = torch.randn(self.samples, h, d, device=self.device, generator=self.generator)
            xs = (1-sigma**2)**.5*nominal+sigma*eps
            us = self.decode(z.expand(len(xs), -1, -1), xs)
            c, f = self._cost(us, us)
            j = int(c.argmin())
            if c[j] < best[1]:
                best = (us[j], c[j], f[j])
            if pool is not None:
                xs, c = torch.cat([pool[0], xs]), torch.cat([pool[1], c])
                pool = None
            mean = (self._weights(c)[:, None, None]*xs).sum(0)
            nominal = mean*norm/mean.norm().clamp_min(1e-6)
            sigma *= self.sigma_decay
        chosen, dist = best[0], best[2]
        if self.select != 'best' and self.iters > 0:
            u = self.decode(z, nominal[None])
            c, f = self._cost(u, u)
            if self.select == 'mean' or c[0] <= best[1]:
                chosen, dist = u[0], f[0]
        self.last_distance = dist
        return chosen

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            chunk = self.plan_noise(torch.stack(pctx)[None])
            raw = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM).astype(np.float32))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).float().to(self.device))
        return block
