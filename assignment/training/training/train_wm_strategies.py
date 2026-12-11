"""Finetune the StackJEPA predictor with a selectable training strategy on on-policy rollouts.

Strategies (see wm_strategies.py and docs/experiments/wm_training_strategies.md):
  teacher | self | scheduled | diffusion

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
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.training.finetune_onpolicy import (
    Train, evaluate, freeze_for_training, goal_latents, load_shards,
)
from assignment.training.training.jepa import load_model, save_model, with_noise_conditioning
from assignment.training.training.wm_strategies import SCHEDULES, STRATEGIES, schedule_value, strategy_loss

# Settings that define a run; --resume refuses a last.pt whose values differ.
RUN_KEYS = ('strategy', 'data', 'init', 'goals', 'steps', 'batch', 'lr', 'warmup', 'weight_decay', 'horizon',
            'seed', 'ss_schedule', 'ss_start', 'ss_end', 'ss_initial', 'ss_final', 'ss_detach', 'df_max_level',
            'df_clean_prob', 'df_pred_level', 'test_fraction')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--strategy', choices=STRATEGIES, required=True)
    p.add_argument('--data', type=Path, required=True, help='On-policy shard directory (train-*.npz, val-*.npz)')
    p.add_argument('--init', type=Path, required=True, help='World model to start from (e.g. smwm-c3/pretrain.pt)')
    p.add_argument('--goals', type=Path, required=True, help='Subgoal file covering the val shards')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=60000)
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
    return p


def validate(p, args):
    if not 0 <= args.ss_initial <= 1 or not 0 <= args.ss_final <= 1:
        p.error('--ss-initial and --ss-final must lie in [0, 1]')
    if not 0 <= args.ss_start < args.ss_end <= 1:
        p.error('need 0 <= --ss-start < --ss-end <= 1')
    if not 0 < args.df_max_level <= 1 or not 0 <= args.df_clean_prob < 1 or not 0 <= args.df_pred_level <= 1:
        p.error('need 0 < --df-max-level <= 1, 0 <= --df-clean-prob < 1, 0 <= --df-pred-level <= 1')
    if not 0 <= args.test_fraction < 1:
        p.error('--test-fraction must lie in [0, 1)')
    if args.stop_at is not None and not 1 <= args.stop_at <= args.steps:
        p.error('--stop-at must lie in [1, --steps]')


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


def prepare_val(model, data, goals_path, device, part='all', test_fraction=0.):
    """Val states of the requested scene partition plus their subgoal latents and true costs."""
    val, _ = load_shards(data, 'val')
    if not val:
        raise SystemExit(f'no readable val-*.npz shards in {data}')
    if part not in PARTS:
        raise ValueError(f'part must be one of {PARTS}')
    if part != 'all':
        keep = np.array([scene_part(s, test_fraction) == part for s in val['seed']])
        if not keep.any():
            raise SystemExit(f'no val scenes fall in the {part!r} partition (test fraction {test_fraction})')
        val = {k: v[keep] for k, v in val.items()}
    goals = goal_latents(model, goals_path, val['seed'], device)
    goal = torch.stack([goals[int(s)][int(i)] for s, i in zip(val['seed'], val['goal'])])
    true = (torch.from_numpy(val['tgt'][:, :, -1]).to(device).float() - goal[:, None]).square().sum(-1)
    return val, goal, true


def atomic_save(obj, path):
    tmp = path.with_name('.tmp-' + path.name)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state(device):
    state = dict(torch_rng=torch.get_rng_state())
    if device.type == 'cuda':
        state['cuda_rng'] = torch.cuda.get_rng_state(device)
    return state


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    validate(p, args)
    device = torch.device(args.device)
    stop_at = args.stop_at or args.steps
    args.out.mkdir(parents=True, exist_ok=True)
    last_path = args.out/'last.pt'
    if last_path.exists() and not args.resume:
        raise SystemExit(f'{last_path} exists; pass --resume to continue it or choose a new --out')
    torch.manual_seed(args.seed)

    model, info = load_model(args.init, device)
    train = Train(args.data, device)
    if not train.n:
        raise SystemExit(f'no readable train-*.npz shards in {args.data}')
    c, data_h = model.cfg.context, train.chunks.size(2)
    if train.ctx.size(1) != c:
        raise SystemExit(f'shards hold {train.ctx.size(1)} context latents, the world model uses {c}')
    if not 1 <= args.horizon <= data_h:
        raise SystemExit(f'--horizon must lie in [1, {data_h}] (recorded chunk length)')
    noise_stats = None
    if args.strategy == 'diffusion' and not model.cfg.noise_cond:
        flat = train.ctx.float().flatten(0, 1)
        noise_stats = dict(mean=flat.mean(0).tolist(), std=flat.std(0).tolist())
        model = with_noise_conditioning(model, noise_stats['mean'], noise_stats['std'], args.df_pred_level)
    freeze_for_training(model)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1., s / args.steps))))
    data_gen = torch.Generator(device).manual_seed(args.seed)
    strat_gen = torch.Generator(device).manual_seed(args.seed + 1)
    all_val, _ = load_shards(args.data, 'val')
    leaked = set(int(s) for s in train.seeds) & set(int(s) for s in all_val.get('seed', []))
    if leaked:
        raise SystemExit(f'{len(leaked)} scenes appear in both train and val shards, e.g. {sorted(leaked)[:5]}')
    partition = scene_partition(all_val['seed'], args.test_fraction)
    val, goal, true = prepare_val(model, args.data, args.goals, device, 'select', args.test_fraction)

    start, best = 0, math.inf
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        if st['run'] != run_config(args):
            raise SystemExit(f'{last_path} was written by a different run:\n{st["run"]}\nvs\n{run_config(args)}')
        if st['config'] != asdict(model.cfg):
            raise SystemExit(f'{last_path} model config {st["config"]} differs from {asdict(model.cfg)}')
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        data_gen.set_state(st['data_gen'].cpu())
        strat_gen.set_state(st['strat_gen'].cpu())
        torch.set_rng_state(st['torch_rng'].cpu())
        if 'cuda_rng' in st and device.type == 'cuda':
            torch.cuda.set_rng_state(st['cuda_rng'].cpu(), device)
        start, best = st['step'], st['best']
        freeze_for_training(model)
        if start >= stop_at:
            print(json.dumps(dict(already_at=start, stop_at=stop_at)), flush=True)
            return

    run = dict(run=run_config(args), config=asdict(model.cfg), train_states=train.n, candidates=train.k,
               data_horizon=data_h, select_states=len(val['seed']), select_scenes=partition['select'],
               test_scenes=partition['test'], shards=[str(f) for f in train.files],
               trainable=sum(q.numel() for q in params), noise_stats=noise_stats, resumed_from=start or None)
    (args.out / ('run.json' if start == 0 else f'run-resume{start:06d}.json')).write_text(json.dumps(run, indent=1))
    meta = dict(info, onpolicy=str(args.data), init=str(args.init), strategy=args.strategy, run=run_config(args))
    log = open(args.out / 'train-log.jsonl', 'a')

    def emit(row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + '\n')
        log.flush()

    def run_eval(step):
        nonlocal best
        out = evaluate(model, val, goal, true, device)
        freeze_for_training(model)
        save_model(args.out / 'latest.pt', model, dict(meta, step=step))
        saved = out['regret'] < best
        if saved:
            best = out['regret']
            save_model(args.out / 'model.pt', model, dict(meta, step=step))
        return dict(step=step, eval=out, saved=saved)

    def save_last(step):
        atomic_save(dict(step=step, best=best, run=run_config(args), config=asdict(model.cfg),
                         model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         data_gen=data_gen.get_state(), strat_gen=strat_gen.get_state(), **rng_state(device)),
                    last_path)

    try:
        train_loop(args, model, train, params, opt, sched, data_gen, strat_gen, start, stop_at, emit, run_eval,
                   save_last)
    finally:
        log.close()
    if stop_at == args.steps:
        save_model(args.out / 'final.pt', model, dict(meta, step=args.steps))


def train_loop(args, model, train, params, opt, sched, data_gen, strat_gen, start, stop_at, emit, run_eval,
               save_last):
    if start == 0:
        emit(run_eval(0))
    c, h, t0, sums, n = model.cfg.context, args.horizon, time.time(), {}, 0
    for step in range(start + 1, stop_at + 1):
        ctx, acts, tgt = train.sample(args.batch, data_gen)
        prob = schedule_value(step - 1, args.steps, args.ss_schedule, args.ss_start, args.ss_end,
                              args.ss_initial, args.ss_final) if args.strategy == 'scheduled' else 0.
        per = strategy_loss(args.strategy, model, ctx, acts[:, :c - 1 + h], tgt[:, :h], prob=prob,
                            generator=strat_gen, detach=args.ss_detach, max_level=args.df_max_level,
                            clean_prob=args.df_clean_prob)
        loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        opt.step()
        sched.step()
        for key, v in (('loss', loss.item()), ('h1', per[0].item()), ('hlast', per[-1].item()), ('grad', grad)):
            sums[key] = sums.get(key, 0.) + v
        n += 1
        if step % args.log_every == 0 or step == stop_at:
            emit(dict(step=step, lr=sched.get_last_lr()[0], prob=prob, sec_per_step=round((time.time() - t0) / n, 4),
                      **{k: v / n for k, v in sums.items()}))
            t0, sums, n = time.time(), {}, 0
        if step % args.eval_every == 0 or step == args.steps:
            emit(run_eval(step))
        if step % args.save_every == 0 or step == stop_at:
            save_last(step)


if __name__ == '__main__':
    main()
