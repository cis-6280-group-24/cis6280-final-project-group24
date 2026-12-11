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
