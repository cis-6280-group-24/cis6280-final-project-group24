"""Finetune the StackJEPA predictor with a selectable training strategy on on-policy rollouts.

Strategies (see wm_strategies.py and docs/experiments/wm_training_strategies.md):
  teacher | self | scheduled | diffusion | diffusion-full

Objectives (--objective, independent of the strategy):
  prediction  the strategy's per-step latent MSE, weighted over the horizon by --horizon-weight
              (uniform = the plain mean used so far; linear / exp / final emphasize late steps)
  ranking     candidate-ranking loss only (--rank-loss listnet|pairwise), on open-loop rollouts of
              --rank-candidates candidates of --rank-states states per step (needs --strategy self,
              since the ranking rollout is the open-loop rollout)
  combined    horizon-weighted prediction loss + --rank-weight x ranking loss

Exactly as in Stage 4 (finetune_onpolicy.py), the encoder and projector stay frozen, so the latent
space, the policy trained on it (including the three-frame policy) and all subgoal latents are
unchanged; only the predictor, its output projection (BatchNorm kept in eval mode), the action
encoder and, for diffusion forcing, the new zero-initialized noise-level embedding are trained.
Data, batch size, learning-rate schedule, prediction horizon and number of steps are shared
across strategies; only --strategy and its own options differ.

Outputs in --out:
  run.json        resolved settings, shard list, data sizes (run-resume<step>.json on resume)
  train-log.jsonl training rows every --log-every steps and evaluation rows
  last.pt         full training state (model, optimizer, scheduler, RNGs, best score) for --resume
  latest.pt       model at the latest evaluation      } load_model-compatible: usable by the
  model.pt        model with the best val regret      } planners and evaluate_wm_strategies
  final.pt        model at the last step (the unselected endpoint used for comparisons)

Example:
  python -m assignment.training.training.train_wm_strategies --strategy scheduled \
    --ss-schedule cosine --data dataset/onpolicy-smwm-c3 --init checkpoints/jepa/smwm-c3/pretrain.pt \
    --goals dataset/goals/scripted-val300-every80/goals.npz --out runs/wm-scheduled-cosine
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
import random
import uuid
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.training.finetune_onpolicy import (
    Train, evaluate, freeze_for_training, goal_latents, load_shards,
)
from assignment.training.training import jepa
from assignment.training.training.durable_checkpoint import atomic_torch, load_generation, save_generation
from assignment.training.training.jepa import load_model, with_noise_conditioning
from assignment.training.training.wm_strategies import (
    HORIZON_WEIGHTS, OBJECTIVES, RANK_LOSSES, SCHEDULES, STRATEGIES, candidate_ranking, horizon_weights,
    sample_candidates, schedule_value, strategy_loss,
)

# Settings that define a run; --resume refuses a last.pt whose values differ.
RUN_KEYS = ('strategy', 'data', 'init', 'goals', 'steps', 'batch', 'lr', 'warmup', 'weight_decay', 'horizon',
            'seed', 'ss_schedule', 'ss_start', 'ss_end', 'ss_initial', 'ss_final', 'ss_detach', 'df_max_level',
            'df_clean_prob', 'df_pred_level', 'df_sample_steps', 'test_fraction', 'budget', 'budget_seconds',
            'objective', 'horizon_weight', 'horizon_gamma', 'rank_loss', 'rank_weight', 'rank_states',
            'rank_candidates', 'rank_temperature', 'precision')
PRECISIONS = ('auto', 'fp32')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--strategy', choices=STRATEGIES, required=True)
    p.add_argument('--data', type=Path, required=True, help='On-policy shard directory (train-*.npz, val-*.npz)')
    p.add_argument('--init', type=Path, required=True, help='World model to start from (e.g. smwm-c3/pretrain.pt)')
    p.add_argument('--goals', type=Path, required=True, help='Subgoal file covering the val shards')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=60000, help='Optimizer steps (--budget steps)')
    p.add_argument('--budget', choices=('steps', 'time'), default='steps',
                   help='steps: every strategy trains --steps steps (equal samples and FLOPs); time: each strategy '
                        'gets --budget-seconds of measured training time, converted once into a step count by a '
                        'short calibration (equal wall-clock compute)')
    p.add_argument('--budget-seconds', type=float, default=None, help='Training-time budget for --budget time '
                   '(evaluation and checkpointing are excluded)')
    p.add_argument('--calibrate-steps', type=int, default=30, help='Timed steps for --budget time')
    p.add_argument('--calibrate-only', action='store_true',
                   help='Measure seconds per step, print the step counts for --budget-seconds, and exit')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--weight-decay', type=float, default=1e-3)
    p.add_argument('--horizon', type=int, default=16, help='Training prediction horizon (<= data chunk length); '
                   'evaluation always uses the full recorded horizon')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test-fraction', type=float, default=.5,
                   help='Fraction of val scenes held out as a scene-disjoint test split; evaluation during training '
                        'and model.pt selection use only the remaining "select" scenes')
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--save-every', type=int, default=2000, help='Write last.pt every this many steps')
    p.add_argument('--resume', action='store_true', help='Continue from <out>/last.pt')
    p.add_argument('--stop-at', type=int, default=None, help='End this invocation at step N (resume later)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--durable', action='store_true', help='Two checksummed recovery generations; Drive-safe writes')
    p.add_argument('--eval-chunk', type=int, default=256, help='Validation states per forward chunk')
    p.add_argument('--data-device', choices=('gpu', 'cpu', 'mmap'), default='gpu',
                   help='Where the train shards live: gpu (fastest) or cpu (pinned host memory, one batch copied '
                        'per step; for small GPUs), or mmap (disk-backed arrays). Sampling is identical for the same seed')
    p.add_argument('--precision', choices=PRECISIONS, default='auto',
                   help='auto: bfloat16 autocast on GPUs with native bf16 (the existing behaviour), float32 '
                        'master weights and optimizer; fp32: no autocast (reference / debugging)')
    g = p.add_argument_group('objective')
    g.add_argument('--objective', choices=OBJECTIVES, default='prediction')
    g.add_argument('--horizon-weight', choices=HORIZON_WEIGHTS, default='uniform',
                   help='Weighting of the per-step prediction MSE over the horizon (normalized to mean 1)')
    g.add_argument('--horizon-gamma', type=float, default=1.1, help='Ratio between consecutive step weights '
                   'for --horizon-weight exp')
    g.add_argument('--rank-loss', choices=RANK_LOSSES, default='listnet')
    g.add_argument('--rank-weight', type=float, default=1.,
                   help='Weight of the ranking loss for --objective combined')
    g.add_argument('--rank-states', type=int, default=16, help='States per step for the ranking loss')
    g.add_argument('--rank-candidates', type=int, default=16,
                   help='Candidates per state for the ranking loss (capped at the recorded K; one is the anchor)')
    g.add_argument('--rank-temperature', type=float, default=1.,
                   help='Softmax / logistic temperature in units of the per-state true-cost std')
    g = p.add_argument_group('scheduled sampling')
    g.add_argument('--ss-schedule', choices=SCHEDULES, default='linear')
    g.add_argument('--ss-start', type=float, default=0., help='Fraction of training where the ramp starts')
    g.add_argument('--ss-end', type=float, default=1., help='Fraction of training where the ramp ends')
    g.add_argument('--ss-initial', '--ss-min', dest='ss_initial', type=float, default=0.,
                   help='Probability of feeding back a prediction before the ramp')
    g.add_argument('--ss-final', '--ss-max', dest='ss_final', type=float, default=1.,
                   help='... after the ramp (may be below --ss-initial); the constant schedule uses this value '
                        'throughout, e.g. --ss-schedule constant --ss-final 0.5 for a fixed 50/50 mixture')
    g.add_argument('--ss-detach', action='store_true', help='No gradient through fed-back predictions')
    g = p.add_argument_group('diffusion forcing')
    g.add_argument('--df-max-level', type=float, default=1., help='Token noise levels are drawn from U(0, this)')
    g.add_argument('--df-clean-prob', type=float, default=0., help='Probability that a token is left clean')
    g.add_argument('--df-pred-level', type=float, default=0., help='Level assigned to predicted tokens in rollouts '
                   '(stored in the checkpoint; evaluate_wm_strategies --pred-level overrides it)')
    g.add_argument('--df-sample-steps', type=int, default=10, help='diffusion-full: denoising steps per predicted '
                   'latent in rollouts (stored in the checkpoint; evaluate_wm_strategies --sample-steps overrides it)')
    return p


def validate(p, args):
    if not 0 <= args.ss_initial <= 1 or not 0 <= args.ss_final <= 1:
        p.error('--ss-initial and --ss-final must lie in [0, 1]')
    if not 0 <= args.ss_start < args.ss_end <= 1:
        p.error('need 0 <= --ss-start < --ss-end <= 1')
    if not 0 < args.df_max_level <= 1 or not 0 <= args.df_clean_prob < 1 or not 0 <= args.df_pred_level <= 1:
        p.error('need 0 < --df-max-level <= 1, 0 <= --df-clean-prob < 1, 0 <= --df-pred-level <= 1')
    if args.strategy == 'diffusion-full' and args.df_max_level != 1:
        p.error('diffusion-full samples every rollout step from pure noise, so training must cover levels up to 1 '
                '(--df-max-level 1)')
    if args.df_sample_steps < 1:
        p.error('--df-sample-steps must be positive')
    if not 0 <= args.test_fraction < 1:
        p.error('--test-fraction must lie in [0, 1)')
    if args.budget == 'time' and not (args.budget_seconds and args.budget_seconds > 0):
        p.error('--budget time needs a positive --budget-seconds')
    if args.budget == 'steps' and args.budget_seconds is not None:
        p.error('--budget-seconds only applies to --budget time')
    if args.calibrate_steps < 1:
        p.error('--calibrate-steps must be positive')
    if args.horizon_gamma <= 0:
        p.error('--horizon-gamma must be positive')
    if args.objective != 'prediction':
        if args.rank_states < 1 or args.rank_candidates < 3 or args.rank_temperature <= 0:
            p.error('need --rank-states >= 1, --rank-candidates >= 3 and a positive --rank-temperature')
        if args.objective == 'ranking' and args.strategy != 'self':
            p.error('--objective ranking trains only through the open-loop ranking rollout; use --strategy self')
        if args.objective == 'combined' and args.rank_weight <= 0:
            p.error('--objective combined needs a positive --rank-weight')


def run_config(args):
    return json.loads(json.dumps({k: getattr(args, k) for k in RUN_KEYS}, default=str))


SPLIT_SALT = 'wm-scene-split-v1'
PARTS = ('select', 'test', 'all')


def scene_part(seed, test_fraction):
    """'test' or 'select' for a val scene: a fixed hash of the scene seed, so the partition is
    scene-disjoint, independent of shard order and identical in training and evaluation."""
    if test_fraction <= 0:
        return 'select'
    digest = hashlib.sha256(f'{SPLIT_SALT}:{int(seed)}'.encode()).digest()
    return 'test' if int.from_bytes(digest[:8], 'big') / 2**64 < test_fraction else 'select'


def scene_partition(seeds, test_fraction):
    out = dict(select=set(), test=set())
    for s in set(int(x) for x in seeds):
        out[scene_part(s, test_fraction)].add(s)
    return {k: sorted(v) for k, v in out.items()}


def prepare_val(model, data, goals_path, device, part='all', test_fraction=0., mapped=False):
    """Val states of the requested scene partition plus their subgoal latents and true costs."""
    val, _ = load_shards(data, 'val', mapped=mapped)
    if not val:
        raise SystemExit(f'no readable val-*.npz shards in {data}')
    if part not in PARTS:
        raise ValueError(f'part must be one of {PARTS}')
    if part != 'all':
        keep = np.array([scene_part(s, test_fraction) == part for s in val['seed']])
        if not keep.any():
            raise SystemExit(f'no val scenes fall in the {part!r} partition (test fraction {test_fraction})')
        if mapped:
            from assignment.training.training.mapped_shards import IndexedRows
            indices = np.flatnonzero(keep)
            val = {k: v[keep] if k in ('seed', 'step', 'goal') else IndexedRows(v, indices)
                   for k, v in val.items()}
        else:
            val = {k: v[keep] for k, v in val.items()}
    goals = goal_latents(model, goals_path, val['seed'], device, mapped=mapped)
    goal = torch.stack([goals[int(s)][int(i)] for s, i in zip(val['seed'], val['goal'])])
    true = (torch.from_numpy(val['tgt'][:, :, -1]).to(device).float() - goal[:, None]).square().sum(-1)
    return val, goal, true


def atomic_save(obj, path):
    tmp = path.with_name('.tmp-' + path.name)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state(device):
    state = dict(torch_rng=torch.get_rng_state(), python_rng=random.getstate(), numpy_rng=np.random.get_state())
    if device.type == 'cuda':
        state['cuda_rng'] = torch.cuda.get_rng_state(device)
    return state


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    validate(p, args)
    device = torch.device(args.device)
    if args.precision == 'fp32':
        jepa.AMP_OVERRIDE = torch.float32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    last_path = args.out/'last.pt'
    if args.eval_chunk < 1 or min(args.log_every, args.eval_every, args.save_every, args.warmup) < 1:
        p.error('chunk and interval values must be positive')
    if args.durable and not args.resume and list((args.out / 'resume').glob('step-*.json')):
        raise SystemExit('Recovery state exists; use --resume')
    if last_path.exists() and not args.resume and not args.calibrate_only:
        raise SystemExit(f'{last_path} exists; pass --resume to continue it or choose a new --out')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    model, info = load_model(args.init, device)
    train = Train(args.data, device, args.data_device if args.data_device != 'gpu' else None)
    if not train.n:
        raise SystemExit(f'no readable train-*.npz shards in {args.data}')
    c, data_h = model.cfg.context, train.chunks.size(2)
    if train.ctx.size(1) != c:
        raise SystemExit(f'shards hold {train.ctx.size(1)} context latents, the world model uses {c}')
    if not 1 <= args.horizon <= data_h:
        raise SystemExit(f'--horizon must lie in [1, {data_h}] (recorded chunk length)')
    noise_stats = None
    full = args.strategy == 'diffusion-full'
    if args.strategy.startswith('diffusion') and (not model.cfg.noise_cond or full and not model.cfg.noise_target):
        flat = train.ctx.to(device).float().flatten(0, 1)
        noise_stats = dict(mean=flat.mean(0).tolist(), std=flat.std(0).tolist())
        model = with_noise_conditioning(model, noise_stats['mean'], noise_stats['std'], args.df_pred_level,
                                        target=full, sample_steps=args.df_sample_steps)
    if model.cfg.noise_target and not full:
        raise SystemExit('--init is a full diffusion-forcing model; only --strategy diffusion-full can train it')
    freeze_for_training(model)
    st = torch.load(last_path, map_location=device, weights_only=False) if args.resume and last_path.exists() \
        else None
    if args.durable and args.resume:
        st = load_generation(args.out)
    calibration = None
    if args.calibrate_only or (args.budget == 'time' and st is None):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        try:
            sec = calibrate(args, model, train, device, args.calibrate_steps)
        except torch.cuda.OutOfMemoryError:
            if not args.calibrate_only:
                raise
            print(json.dumps(dict(strategy=args.strategy, objective=args.objective, batch=args.batch, oom=True)),
                  flush=True)
            raise SystemExit(3)
        calibration = dict(sec_per_step=sec, calibrate_steps=args.calibrate_steps, device=str(device),
                           gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                           **memory_profile(device, train))
        if args.calibrate_only:
            budgets = [args.budget_seconds] if args.budget_seconds else [3600., 4 * 3600., 12 * 3600.]
            print(json.dumps(dict(strategy=args.strategy, objective=args.objective, batch=args.batch,
                                  samples_per_s=round(args.batch / sec, 1), **calibration, **compute_profile(args),
                                  steps_for_seconds={str(b): max(1, int(b // sec)) for b in budgets})), flush=True)
            return
        args.steps = max(1, int(args.budget_seconds // sec))
    elif args.budget == 'time':
        args.steps = st['run']['steps']  # resolved once, at the start of the run
        calibration = st.get('calibration')
    stop_at = args.stop_at or args.steps
    if not 1 <= stop_at <= args.steps:
        raise SystemExit(f'--stop-at must lie in [1, {args.steps}]')
    args.out.mkdir(parents=True, exist_ok=True)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1., s / args.steps))))
    data_gen = torch.Generator(device).manual_seed(args.seed)
    strat_gen = torch.Generator(device).manual_seed(args.seed + 1)
    # The ranking samples have their own stream, so prediction batches are identical across objectives.
    rank_gen = torch.Generator(device).manual_seed(args.seed + 2)
    all_val, _ = load_shards(args.data, 'val', mapped=args.data_device == 'mmap')
    leaked = set(int(s) for s in train.seeds) & set(int(s) for s in all_val.get('seed', []))
    if leaked:
        raise SystemExit(f'{len(leaked)} scenes appear in both train and val shards, e.g. {sorted(leaked)[:5]}')
    partition = scene_partition(all_val['seed'], args.test_fraction)
    del all_val
    val, goal, true = prepare_val(model, args.data, args.goals, device, 'select', args.test_fraction,
                                 mapped=args.data_device == 'mmap')

    start, best, clock = 0, math.inf, dict(train_s=0.)
    if st is not None:
        if st['run'] != run_config(args):
            raise SystemExit(f'{last_path} was written by a different run:\n{st["run"]}\nvs\n{run_config(args)}')
        if st['config'] != asdict(model.cfg):
            raise SystemExit(f'{last_path} model config {st["config"]} differs from {asdict(model.cfg)}')
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        data_gen.set_state(st['data_gen'].cpu())
        strat_gen.set_state(st['strat_gen'].cpu())
        rank_gen.set_state(st['rank_gen'].cpu())
        torch.set_rng_state(st['torch_rng'].cpu())
        if 'python_rng' in st:
            random.setstate(st['python_rng'])
            np.random.set_state(st['numpy_rng'])
        if 'cuda_rng' in st and device.type == 'cuda':
            torch.cuda.set_rng_state(st['cuda_rng'].cpu(), device)
        start, best, clock['train_s'] = st['step'], st['best'], st.get('train_s', 0.)
        freeze_for_training(model)
        if args.durable:
            for name in ('model.pt', 'latest.pt'):
                if name in st:
                    atomic_torch(args.out / name, st[name])
        if start >= stop_at:
            if start == args.steps and not (args.out / 'final.pt').exists():
                save_model(args.out / 'final.pt', model, dict(info, step=start, run=run_config(args),
                           strategy=args.strategy, train_s=clock['train_s']))
            print(json.dumps(dict(already_at=start, stop_at=stop_at)), flush=True)
            return

    run = dict(run=run_config(args), config=asdict(model.cfg), train_states=train.n, candidates=train.k,
               data_horizon=data_h, select_states=len(val['seed']), select_scenes=partition['select'],
               test_scenes=partition['test'], shards=[str(f) for f in train.files],
               trainable=sum(q.numel() for q in params), noise_stats=noise_stats, resumed_from=start or None,
               compute=dict(compute_profile(args), calibration=calibration))
    run_name = f'run-{start:06d}-{uuid.uuid4().hex}.json' if args.durable else (
        'run.json' if start == 0 else f'run-resume{start:06d}.json')
    (args.out / run_name).write_text(json.dumps(run, indent=1))
    meta = dict(info, onpolicy=str(args.data), init=str(args.init), strategy=args.strategy, run=run_config(args))
    log_name = ('train-log-' + uuid.uuid4().hex + '.jsonl') if args.durable else 'train-log.jsonl'
    log = open(args.out / log_name, 'a')
    selection_metrics = st.get('selection_metrics') if st else None

    def emit(row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + '\n')
        log.flush()

    def run_eval(step):
        nonlocal best, selection_metrics
        out = evaluate(model, val, goal, true, device, chunk=args.eval_chunk)
        selection_metrics = dict(step=step, **out)
        freeze_for_training(model)
        save_model(args.out / 'latest.pt', model, dict(meta, step=step))
        saved = out['regret'] < best
        if saved:
            best = out['regret']
            save_model(args.out / 'model.pt', model, dict(meta, step=step))
        return dict(step=step, eval=out, saved=saved)

    def save_last(step):
        state = dict(step=step, best=best, run=run_config(args), config=asdict(model.cfg),
                         train_s=clock['train_s'], calibration=calibration,
                         model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         data_gen=data_gen.get_state(), strat_gen=strat_gen.get_state(),
                         rank_gen=rank_gen.get_state(), **rng_state(device))
        if args.durable:
            state['selection_metrics'] = selection_metrics
            for name in ('model.pt', 'latest.pt'):
                state[name] = torch.load(args.out / name, map_location='cpu', weights_only=False)
            save_generation(args.out, state)
        else:
            atomic_save(state, last_path)

    try:
        train_loop(args, model, train, params, opt, sched, (data_gen, strat_gen, rank_gen), start, stop_at, emit,
                   run_eval, save_last, clock)
    finally:
        log.close()
    if stop_at == args.steps:
        save_model(args.out / 'final.pt', model, dict(meta, step=args.steps, train_s=round(clock['train_s'], 2)))


def save_model(path, model, info):
    atomic_torch(path, dict(state_dict=model.state_dict(), config=jepa.portable_config(model.cfg), info=info))


def scheduled_prob(args, step):
    if args.strategy != 'scheduled':
        return 0.
    return schedule_value(step, args.steps, args.ss_schedule, args.ss_start, args.ss_end, args.ss_initial,
                          args.ss_final)


def objective_loss(args, model, train, gens, prob):
    """(loss, per-step MSE (H,) for logging, extra log values) of one batch under --objective."""
    data_gen, strat_gen, rank_gen = gens
    c, h = model.cfg.context, args.horizon
    extra, loss, per = {}, 0., None
    if args.objective != 'ranking':
        ctx, acts, tgt = train.sample(args.batch, data_gen)
        per = strategy_loss(args.strategy, model, ctx, acts[:, :c - 1 + h], tgt[:, :h], prob=prob,
                            generator=strat_gen, detach=args.ss_detach, max_level=args.df_max_level,
                            clean_prob=args.df_clean_prob)
        pred_loss = (horizon_weights(h, args.horizon_weight, args.horizon_gamma, per.device) * per).mean()
        extra['pred_loss'] = pred_loss
        loss = pred_loss
    if args.objective != 'prediction':
        ctx, past, chunks, tgt = sample_candidates(train, args.rank_states, args.rank_candidates, rank_gen)
        rank, rank_per = candidate_ranking(model, ctx, past, chunks[:, :, :h], tgt[:, :, :h], args.rank_loss,
                                           args.rank_temperature, rank_gen)
        extra['rank_loss'] = rank
        loss = rank if args.objective == 'ranking' else loss + args.rank_weight * rank
        per = rank_per.detach() if per is None else per
    return loss, per, extra


def train_step(args, model, train, params, opt, gens, prob):
    """One optimizer step; returns (loss, per-step losses, gradient norm, extra log values). The loss
    read syncs the GPU."""
    loss, per, extra = objective_loss(args, model, train, gens, prob)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = float(torch.nn.utils.clip_grad_norm_(params, 1.))
    opt.step()
    return loss.item(), per.detach(), grad, {k: float(v) for k, v in extra.items()}


def memory_profile(device, train):
    """Peak memory of the steps measured since the last reset plus the dataset size (GiB; data_on
    says whether it is GPU-resident and so included in the peaks)."""
    if device.type != 'cuda':
        return {}
    gib = 2**30
    data = sum(t.numel() * t.element_size() for t in (train.ctx, train.past, train.chunks, train.tgt))
    return dict(peak_alloc_gib=round(torch.cuda.max_memory_allocated(device) / gib, 3),
                peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / gib, 3),
                data_gib=round(data / gib, 3), data_on=train.store.type,
                total_gib=round(torch.cuda.get_device_properties(device).total_memory / gib, 3))


def calibrate(args, model, train, device, steps, warmup=3):
    """Median seconds per optimizer step, measured on a throwaway copy of the model and optimizer with
    their own generators; the global RNG state is restored, so the real run is unaffected."""
    saved = rng_state(device)
    copy = deepcopy(model)
    freeze_for_training(copy)
    params = [q for q in copy.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    gens = tuple(torch.Generator(device).manual_seed(args.seed + 10**6 + i) for i in range(3))
    prob = scheduled_prob(args, args.steps // 2)  # mid-training: the representative code path for the schedule
    times = []
    for _ in range(warmup + steps):
        t0 = time.perf_counter()
        train_step(args, copy, train, params, opt, gens, prob)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    torch.set_rng_state(saved['torch_rng'])
    if 'cuda_rng' in saved:
        torch.cuda.set_rng_state(saved['cuda_rng'], device)
    return float(np.median(times[warmup:]))


def compute_profile(args):
    """Analytic per-step cost. Every strategy evaluates B*H predictor windows of C tokens forward and
    backward, so FLOPs per step match; strategies differ in how many of those calls must run one
    after another (and hence in wall-clock time and activation memory). The ranking loss adds
    rank_states * rank_candidates open-loop rollouts of H sequential steps (times the denoising
    steps for full diffusion models)."""
    pred = args.objective != 'ranking'
    rank = args.objective != 'prediction'
    sequential = 1 if args.strategy in ('teacher', 'diffusion', 'diffusion-full') else args.horizon
    windows = args.batch * args.horizon if pred else 0
    if rank:
        per_step = args.df_sample_steps if args.strategy == 'diffusion-full' else 1
        windows += args.rank_states * args.rank_candidates * args.horizon * per_step
        sequential = max(sequential if pred else 1, args.horizon * per_step)
    return dict(windows_per_step=windows, sequential_predictor_calls=sequential)


def train_loop(args, model, train, params, opt, sched, gens, start, stop_at, emit, run_eval, save_last, clock):
    if start == 0:
        emit(run_eval(0))
    t0, sums, n = time.time(), {}, 0
    for step in range(start + 1, stop_at + 1):
        prob = scheduled_prob(args, step - 1)
        ts = time.perf_counter()
        loss, per, grad, extra = train_step(args, model, train, params, opt, gens, prob)
        sched.step()
        clock['train_s'] += time.perf_counter() - ts
        for key, v in (('loss', loss), ('h1', float(per[0])), ('hlast', float(per[-1])), ('grad', grad),
                       *extra.items()):
            sums[key] = sums.get(key, 0.) + v
        n += 1
        if step % args.log_every == 0 or step == stop_at:
            emit(dict(step=step, lr=sched.get_last_lr()[0], prob=prob, sec_per_step=round((time.time() - t0) / n, 4),
                      train_s=round(clock['train_s'], 2), **{k: v / n for k, v in sums.items()}))
            t0, sums, n = time.time(), {}, 0
        if step % args.eval_every == 0 or step == args.steps or step == stop_at:
            emit(run_eval(step))  # stop_at: a screening run (--stop-at) always ends with a scored checkpoint
        if step % args.save_every == 0 or step == stop_at:
            save_last(step)


if __name__ == '__main__':
    main()
