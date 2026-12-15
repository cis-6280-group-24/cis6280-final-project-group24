"""Training strategies for the StackJEPA predictor on on-policy chunk rollouts.

Every strategy sees the same sample: C real context latents z_0..z_{C-1}, the C-1 action blocks
executed between them, a candidate chunk of H action blocks, and the H true latents
z_C..z_{C+H-1} reached by executing that chunk (the Stage 4 on-policy shards). Each returns the
(H,) vector of per-step latent MSEs, averaged over the batch; the training loss is its mean.

  teacher    every window of C inputs is ground truth (parallel, one predictor call)
  self       inputs are the model's own predictions after the context, backpropagated through
             the whole rollout (the existing finetune_onpolicy objective, reused unchanged)
  scheduled  at each step and sample, the next input is the prediction with probability p and
             the ground truth otherwise; p follows a schedule over training
  diffusion  diffusion forcing on the conditioning tokens: every input token gets its own noise
             level k ~ U(0, k_max), is corrupted to (1-k) z + k eps in standardized latent space,
             and the predictor (told each token's level) regresses the clean next latent
             (simplified: noisy, level-tagged history; the prediction stays deterministic)
  diffusion-full
             full diffusion forcing: the predicted token is noised too, the predictor denoises it,
             and every rollout step generates the next latent with a few denoising steps

Objectives (train_wm_strategies --objective) combine a strategy's per-step MSE with a candidate
ranking loss:

  prediction  horizon-weighted MSE of the strategy (--horizon-weight uniform is the plain mean)
  ranking     candidate-ranking loss only (horizon_weights / ranking_loss / candidate_ranking)
  combined    horizon-weighted MSE + --rank-weight x ranking loss

See docs/experiments/wm_training_strategies.md for the derivations and design notes.
"""
import math

import torch

from assignment.training.training.finetune_onpolicy import rollout
from assignment.training.training.jepa import amp_dtype, autocast

STRATEGIES = ('teacher', 'self', 'scheduled', 'diffusion', 'diffusion-full')
SCHEDULES = ('constant', 'linear', 'cosine', 'sigmoid')


def schedule_value(step, total, kind='linear', start=0., end=1., initial=0., final=1., sharpness=10.):
    """Probability of conditioning on a prediction at `step` of `total`.

    The ramp runs from fraction `start` to fraction `end` of training; before it the value is
    `initial`, after it `final` (final < initial gives a decreasing schedule). linear: straight
    ramp; cosine: 0.5 (1 - cos(pi r)), slow at both ends; sigmoid: logistic ramp centred mid-way
    (the inverse-sigmoid decay of Bengio et al., 2015, expressed as the probability of using the
    model), rescaled to hit both endpoints exactly; constant: `final` throughout, e.g. 0.5 for a
    fixed half-teacher, half-self-forcing mixture."""
    if kind not in SCHEDULES:
        raise ValueError(f'unknown schedule {kind!r}; choose from {SCHEDULES}')
    if not (0 <= initial <= 1 and 0 <= final <= 1):
        raise ValueError('probabilities must lie in [0, 1]')
    if kind == 'constant':
        return float(final)
    if not 0 <= start < end <= 1:
        raise ValueError('need 0 <= start < end <= 1')
    r = min(1., max(0., (step/max(total, 1)-start)/(end-start)))
    if kind == 'linear':
        f = r
    elif kind == 'cosine':
        f = .5*(1-math.cos(math.pi*r))
    else:
        lo, hi = 1/(1+math.exp(sharpness/2)), 1/(1+math.exp(-sharpness/2))
        f = (1/(1+math.exp(-sharpness*(r-.5)))-lo)/(hi-lo)
    return float(initial+(final-initial)*f)


def windows(seq, c, n):
    """(B, L, X) -> (B, n, c, X) with window h = seq[:, h:h+c]."""
    return seq.unfold(1, c, 1)[:, :n].movedim(-1, 2)


def _check(model, ctx, acts, tgt):
    c, h = model.cfg.context, tgt.size(1)
    if ctx.size(1) != c:
        raise ValueError(f'context has {ctx.size(1)} latents, the predictor expects {c}')
    if acts.size(1) != c+h-1:
        raise ValueError(f'need {c+h-1} action blocks for {h} steps, got {acts.size(1)}')
    return c, h


def teacher_forcing(model, ctx, acts, tgt, inputs=None, level=None):
    """Per-step MSE when every predictor window holds ground-truth latents.

    inputs/level replace the (C+H-1) conditioning latents and give their noise levels; the
    diffusion strategy uses this to condition on corrupted tokens. Targets stay clean."""
    c, h = _check(model, ctx, acts, tgt)
    seq = torch.cat([ctx, tgt[:, :-1]], 1) if inputs is None else inputs
    dtype = amp_dtype(training=True)
    with autocast(dtype):
        act_emb = model.action_encoder(acts)
    w, a = windows(seq, c, h).flatten(0, 1), windows(act_emb, c, h).flatten(0, 1)
    lv = None if level is None else windows(level[..., None], c, h).flatten(0, 1)[..., 0]
    with autocast(dtype):
        pred = model.predict(w, a, lv)[:, -1]
    return (pred.float().view(tgt.shape)-tgt).square().mean(-1).mean(0)


def self_forcing(model, ctx, acts, tgt):
    """Per-step MSE of the differentiable open-loop rollout (Stage 4 objective)."""
    _check(model, ctx, acts, tgt)
    return (rollout(model, ctx, acts, tgt.size(1), grad=True)-tgt).square().mean(-1).mean(0)


def mixed_rollout(model, ctx, acts, tgt, use_pred, detach=False):
    """Sequential rollout whose next input is the prediction where use_pred (B, H) is True and the
    ground truth elsewhere. All True equals self_forcing, all False equals teacher_forcing.
    detach=True stops gradients through fed-back predictions (classic scheduled sampling)."""
    c, h = _check(model, ctx, acts, tgt)
    dtype = amp_dtype(training=True)
    with autocast(dtype):
        act_emb = model.action_encoder(acts)
    hist, losses = ctx, []
    for i in range(h):
        first = hist.size(1)-c
        with autocast(dtype):
            pred = model.next_latent(hist[:, -c:], act_emb[:, first:first+c])
        pred = pred.float()
        losses.append((pred[:, 0]-tgt[:, i]).square().mean(-1).mean(0))
        fed = pred.detach() if detach else pred
        hist = torch.cat([hist, torch.where(use_pred[:, i, None, None], fed, tgt[:, i:i+1])], 1)
    return torch.stack(losses)


def scheduled_sampling(model, ctx, acts, tgt, prob, generator=None, detach=False):
    """Per-step MSE with each fed-back input drawn independently: prediction w.p. `prob`."""
    if prob <= 0:
        return teacher_forcing(model, ctx, acts, tgt)
    if prob >= 1 and not detach:
        return self_forcing(model, ctx, acts, tgt)
    use = torch.rand(tgt.shape[:2], device=tgt.device, generator=generator) < prob
    return mixed_rollout(model, ctx, acts, tgt, use, detach)


def sample_levels(shape, device, generator=None, max_level=1., clean_prob=0.):
    """Independent per-token noise levels: 0 with probability clean_prob, else U(0, max_level)."""
    k = torch.rand(shape, device=device, generator=generator)*max_level
    if clean_prob > 0:
        k = torch.where(torch.rand(shape, device=device, generator=generator) < clean_prob, torch.zeros_like(k), k)
    return k


def diffusion_forcing(model, ctx, acts, tgt, generator=None, max_level=1., clean_prob=0.):
    """Per-step MSE of clean next-latent prediction from independently noised conditioning tokens."""
    if not model.cfg.noise_cond:
        raise ValueError('diffusion forcing needs a noise-conditioned model (jepa.with_noise_conditioning)')
    seq = torch.cat([ctx, tgt[:, :-1]], 1)
    level = sample_levels(seq.shape[:2], seq.device, generator, max_level, clean_prob)
    eps = torch.randn(seq.shape, device=seq.device, generator=generator)
    return teacher_forcing(model, ctx, acts, tgt, inputs=model.add_noise(seq, level, eps), level=level)


def diffusion_forcing_full(model, ctx, acts, tgt, generator=None, clean_prob=0.):
    """Full diffusion forcing: every token of the C+H sequence, including the ones being predicted,
    gets an independent level k ~ U(0, 1) and is corrupted; position i of each window sees the noisy
    input token i and the noisy token i+1 it must denoise, and the loss regresses the clean latent
    (x0 prediction). Per-step MSE of the last window position, as for the other strategies."""
    if not model.cfg.noise_target:
        raise ValueError('full diffusion forcing needs with_noise_conditioning(..., target=True)')
    c, h = _check(model, ctx, acts, tgt)
    seq = torch.cat([ctx, tgt], 1)
    level = sample_levels(seq.shape[:2], seq.device, generator, 1., clean_prob)
    eps = torch.randn(seq.shape, device=seq.device, generator=generator)
    noisy = model.add_noise(seq, level, eps)
    dtype = amp_dtype(training=True)
    with autocast(dtype):
        act_emb = model.action_encoder(acts)

    def win(x):
        return windows(x, c, h).flatten(0, 1)

    lv = win(level[:, :-1, None])[..., 0]
    target_level = win(level[:, 1:, None])[..., 0]
    with autocast(dtype):
        pred = model.predict(win(noisy[:, :-1]), win(act_emb), lv, win(noisy[:, 1:]), target_level)[:, -1]
    return (pred.float().view(tgt.shape)-tgt).square().mean(-1).mean(0)


OBJECTIVES = ('prediction', 'ranking', 'combined')
HORIZON_WEIGHTS = ('uniform', 'linear', 'exp', 'final')
RANK_LOSSES = ('listnet', 'pairwise')


def horizon_weights(h, kind='uniform', gamma=1.1, device=None):
    """(h,) weights over rollout steps 1..h, normalized to mean 1 so every weighting keeps the
    loss scale of the uniform mean (and hence the learning-rate meaning).

      uniform  1 everywhere (the existing objective)
      linear   proportional to the step index t (late steps count more)
      exp      proportional to gamma**(t-1); gamma > 1 favours late, gamma < 1 early steps
      final    only the last step (the latent the planner scores)"""
    t = torch.arange(1, h+1, dtype=torch.float32, device=device)
    if kind == 'uniform':
        w = torch.ones_like(t)
    elif kind == 'linear':
        w = t
    elif kind == 'exp':
        if gamma <= 0:
            raise ValueError('gamma must be positive')
        w = float(gamma)**(t-1)
    elif kind == 'final':
        w = (t == h).float()
    else:
        raise ValueError(f'unknown horizon weighting {kind!r}; choose from {HORIZON_WEIGHTS}')
    return w*h/w.sum()


def sample_candidates(train, states, candidates, generator):
    """`states` random train states with `candidates` of their K candidate chunks each, drawn
    without replacement: ctx (S, C, D), past (S, C-1, A), chunks (S, k, H, A), tgt (S, k, H, D)."""
    s = torch.randint(train.n, (states,), device=train.device, generator=generator)
    k = min(int(candidates), train.k)
    pick = torch.rand(states, train.k, device=train.device, generator=generator).argsort(1)[:, :k]
    chunks = train.gather(train.chunks, s[:, None], pick).float()
    tgt = train.gather(train.tgt, s[:, None], pick).float()
    return train.gather(train.ctx, s).float(), train.gather(train.past, s).float(), chunks, tgt


def ranking_loss(pred_cost, true_cost, kind='listnet', temperature=1.):
    """Candidate-ranking loss for (S, k) predicted and true costs (lower is better).

    Costs are divided by the per-state std of the true costs (detached), so the loss depends on
    how candidates compare within a state, not on the absolute latent scale.
      listnet   cross-entropy between softmax(-true/T) and softmax(-pred/T) over the candidates
                (Cao et al., 2007): puts most weight on getting the best candidates right
      pairwise  mean logistic loss over candidate pairs with distinct true costs (RankNet,
                Burges et al., 2005): every pair counts equally"""
    scale = true_cost.std(1, keepdim=True).clamp(min=1e-6).detach()*float(temperature)
    pred, true = pred_cost/scale, true_cost/scale
    if kind == 'listnet':
        target = torch.softmax(-true, 1)
        return -(target*torch.log_softmax(-pred, 1)).sum(1).mean()
    if kind == 'pairwise':
        dt = true[:, :, None]-true[:, None]
        dp = pred[:, :, None]-pred[:, None]
        upper = torch.ones_like(dt[0], dtype=torch.bool).triu(1)
        valid = (dt != 0) & upper
        loss = torch.nn.functional.softplus(-torch.sign(dt)*dp)
        return (loss*valid).sum()/valid.sum().clamp(min=1)
    raise ValueError(f'unknown ranking loss {kind!r}; choose from {RANK_LOSSES}')


def candidate_ranking(model, ctx, past, chunks, tgt, kind='listnet', temperature=1., anchor_gen=None):
    """Ranking loss over the candidates of each state, plus their per-step MSE (H,) for logging.

    Every candidate is rolled out open loop and differentiably from the real context, exactly as the
    planner does at inference (finetune_onpolicy.rollout, so noise-conditioned and full diffusion
    models use their own rollout path). Train shards carry no subgoal index (the collector records
    one only on val scenes), so the ranking target is an anchor: the true final latent of one
    randomly chosen candidate of the same state. Candidates are ranked by squared distance of their
    final latent to the anchor (true vs predicted), the same cost form the planner uses with the
    subgoal latent; the anchor's own candidate is excluded from the list. Validation still scores
    ranking against the real subgoals (agree / pairwise / regret)."""
    s, k, h = chunks.shape[:3]
    if k < 3:
        raise ValueError('the ranking loss needs at least 3 candidates per state (one is the anchor)')
    acts = torch.cat([past[:, None].expand(-1, k, -1, -1), chunks], 2).flatten(0, 1)
    pred = rollout(model, ctx[:, None].expand(-1, k, -1, -1).flatten(0, 1), acts, h, grad=True).view(s, k, h, -1)
    per = (pred-tgt).square().mean(-1).mean((0, 1))
    a = torch.randint(k, (s,), device=tgt.device, generator=anchor_gen)
    anchor = tgt[torch.arange(s, device=tgt.device), a, -1]
    keep = torch.arange(k, device=tgt.device)[None] != a[:, None]
    rest = keep.nonzero()[:, 1].view(s, k-1)
    rows = torch.arange(s, device=tgt.device)[:, None]
    true_cost = (tgt[rows, rest, -1]-anchor[:, None]).square().sum(-1)
    pred_cost = (pred[rows, rest, -1]-anchor[:, None]).square().sum(-1)
    return ranking_loss(pred_cost, true_cost, kind, temperature), per


def strategy_loss(name, model, ctx, acts, tgt, *, prob=0., generator=None, detach=False, max_level=1.,
                  clean_prob=0.):
    """Dispatch to one strategy; returns the (H,) per-step MSE vector."""
    if name == 'diffusion-full':
        return diffusion_forcing_full(model, ctx, acts, tgt, generator, clean_prob)
    if name == 'teacher':
        return teacher_forcing(model, ctx, acts, tgt)
    if name == 'self':
        return self_forcing(model, ctx, acts, tgt)
    if name == 'scheduled':
        return scheduled_sampling(model, ctx, acts, tgt, prob, generator, detach)
    if name == 'diffusion':
        return diffusion_forcing(model, ctx, acts, tgt, generator, max_level, clean_prob)
    raise ValueError(f'unknown strategy {name!r}; choose from {STRATEGIES}')
