"""Stage 4. Finetune a world model's predictor on on-policy chunk rollouts.

The encoder and projector stay frozen so the 192-D latent space, the pre-encoded latents,
the policy trained on them, and the subgoal latents remain unchanged; only the predictor,
its output projection (with BatchNorm layers kept in eval mode), and the action encoder
are updated. The training objective is the 16-block open-loop autoregressive rollout MSE
(backpropagated through all 16 rollout steps) between the predicted latents and the true
encoder latents after each executed block of a sampled candidate chunk.

Every --eval-every steps, validation states are scored on per-step rollout MSE, top-1
agreement with the true closest-to-subgoal candidate (agree), and normalized true-cost
ranking regret (regret). latest.pt is written at every evaluation, and model.pt at the start and whenever
regret improves. Train shards are re-read every --reload-every steps so training can run
either on a completed dataset or concurrently while collection writes shards.
"""
import argparse
import glob
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.training.jepa import amp_dtype, autocast, load_model, save_model

KEYS = ('seed', 'step', 'goal', 'past', 'chunks', 'ctx', 'tgt')


def load_shards(root, split, mapped=False):
    if mapped:
        from assignment.training.training.mapped_shards import load_mapped_shards
        return load_mapped_shards(root, split)
    files = sorted(glob.glob(str(Path(root) / f'{split}-r*.npz')))
    parts, loaded = {}, []
    for f in files:
        try:
            with np.load(f) as d:
                item = {k: d[k] for k in KEYS}
        except Exception as e:
            print(f'skipping unreadable shard {f}: {e}', flush=True)
            continue
        loaded.append(f)
        for k, v in item.items():
            parts.setdefault(k, []).append(v)
    return ({k: np.concatenate(v) for k, v in parts.items()} if parts else {}), loaded


def rollout(model, ctx, acts, steps, grad=False):
    """Autoregressive rollout, differentiable when grad=True. ctx (B,C,D), acts (B,C+steps-1,A)."""
    c = model.cfg.context
    dtype = amp_dtype(training=grad)
    levels = model.rollout_levels(ctx.size(0), ctx.size(1), steps, ctx.device)  # None unless noise-conditioned
    with torch.set_grad_enabled(grad):
        with autocast(dtype):
            act_emb = model.action_encoder(acts)
        hist, preds = ctx, []
        for _ in range(steps):
            window = hist[:, -c:]
            first = hist.size(1) - window.size(1)
            level = None if levels is None else levels[:, first:first + window.size(1)]
            with autocast(dtype):
                pred = model.next_latent(window, act_emb[:, first:first + window.size(1)], level)
            preds.append(pred.float())
            hist = torch.cat([hist, preds[-1]], 1)
    return torch.cat(preds, 1)


def freeze_for_training(model):
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(('predictor.', 'pred_proj.', 'action_encoder.', 'noise_embed.',
                                              'target_in.', 'target_embed.')))
    model.eval()
    model.predictor.train()
    model.action_encoder.train()
    for module in model.pred_proj.modules():
        if isinstance(module, torch.nn.Linear):
            module.train()


def goal_latents(model, goals, seeds, device, mapped=False):
    out = {}
    dtype = amp_dtype()
    with np.load(goals) as f:
        row = {s: i for i, s in enumerate(f['seeds'].tolist())}
        if mapped:
            from assignment.training.training.mapped_shards import mapped_member
            sub_frames = mapped_member(goals, 'sub_frames')
        else:
            sub_frames = f['sub_frames']
        sub_count = f['sub_count']
        for s in sorted(set(int(x) for x in seeds)):
            i = row[s]
            frames = torch.from_numpy(sub_frames[i, :sub_count[i]]).to(device)[:, None]
            with torch.no_grad(), autocast(dtype):
                out[s] = model.encode(frames)[:, 0].float()
    return out


@torch.no_grad()
def val_rollouts(model, val, device, chunk=256):
    """Yield (state slice, predicted latents (n, K, H, D), true latents (n, K, H, D)) for every val
    state and candidate, rolled out open loop from the real context."""
    model.eval()
    s, k = val['chunks'].shape[:2]
    for i in range(0, s, chunk):
        sl = slice(i, min(i + chunk, s))
        n = sl.stop - sl.start
        get = lambda key: torch.from_numpy(val[key][sl]).to(device).float()  # noqa: E731
        ctx, past, chunks, tgt = get('ctx'), get('past'), get('chunks'), get('tgt')
        acts = torch.cat([past[:, None].expand(-1, k, -1, -1), chunks], 2).flatten(0, 1)
        pred = rollout(model, ctx[:, None].expand(-1, k, -1, -1).flatten(0, 1), acts, chunks.size(2))
        yield sl, pred.view(n, k, *pred.shape[1:]), tgt


@torch.no_grad()
def evaluate(model, val, goal, true, device, chunk=256):
    finals, err = [], []
    for _, pred, tgt in val_rollouts(model, val, device, chunk):
        finals.append(pred[:, :, -1])
        err.append((pred - tgt).square().mean(-1).flatten(0, 1))
    final, err = torch.cat(finals), torch.cat(err)
    per_step = err.mean(0)
    out = dict(h1=float(per_step[0]), h4=float(per_step[min(3, len(per_step) - 1)]), h16=float(per_step[-1]))
    out.update(ranking_metrics((final - goal[:, None]).square().sum(-1), true))
    out.update(per_step=[round(float(e), 6) for e in per_step], final=float(per_step[-1]),
               mean=float(per_step.mean()))
    return out


def ranking_metrics(pred_cost, true):
    """Candidate-ranking metrics for (S, K) predicted and true costs (lower is better).

    agree:    top-1 accuracy, the predicted best candidate is the truly best one
    regret:   true cost of the predicted pick minus the best true cost, in units of the
              state's true-cost std (0 = perfect pick)
    pairwise: fraction of candidate pairs with distinct true costs that the predicted costs order
              correctly (0.5 = chance, 1 = identical ranking)"""
    pick = pred_cost.argmin(1)
    agree = float((pick == true.argmin(1)).float().mean())
    regret = float(((true.gather(1, pick[:, None])[:, 0] - true.min(1).values) / (true.std(1) + 1e-8)).mean())
    dt = true[:, :, None] - true[:, None]
    dp = pred_cost[:, :, None] - pred_cost[:, None]
    upper = torch.ones_like(dt[0], dtype=torch.bool).triu(1)
    valid = (dt != 0) & upper
    pairwise = float(((dt * dp > 0) & valid).sum() / valid.sum().clamp(min=1))
    return dict(agree=round(agree, 4), regret=round(regret, 4), pairwise=round(pairwise, 4))


class Train:
    """Train shards plus a sampler. `device` is the compute device: random indices are always drawn
    there with the caller's generator, so the batch sequence for a seed is identical whatever
    `store` is. `store` holds the shards: the compute device (default), or 'cpu' for pinned host
    memory with only the gathered batch copied to the GPU (for GPUs too small to hold the data).
    'mmap' uses local disk mappings instead of eager/pinned full-dataset host storage."""

    def __init__(self, root, device, store=None):
        self.device = torch.device(device)
        self.mapped = store == 'mmap'
        self.store = torch.device('cpu' if self.mapped else store) if store is not None else self.device
        self.root, self.files, self.n = root, None, 0
        self.reload()

    def reload(self):
        data, files = load_shards(self.root, 'train', mapped=self.mapped)
        if files == self.files or not data:
            return False
        self.files, self.seeds = files, data['seed']
        pin = not self.mapped and self.store.type == 'cpu' and self.device.type == 'cuda'
        put = (lambda t: t.pin_memory()) if pin else (lambda t: t.to(self.store))
        self.ctx, self.past, self.chunks, self.tgt = (put(torch.from_numpy(data[k]))
                                                      for k in ('ctx', 'past', 'chunks', 'tgt'))
        self.n, self.k = self.chunks.shape[:2]
        return True

    def gather(self, t, *idx):
        """t[idx] on the compute device; indices are moved to the store first if it differs."""
        if self.store == self.device:
            return t[idx]
        out = t[tuple(i.to(self.store) for i in idx)]
        if self.device.type == 'cuda':
            out = out.pin_memory()
        return out.to(self.device, non_blocking=True)

    def sample(self, batch, gen):
        s = torch.randint(self.n, (batch,), device=self.device, generator=gen)
        c = torch.randint(self.k, (batch,), device=self.device, generator=gen)
        acts = torch.cat([self.gather(self.past, s), self.gather(self.chunks, s, c)], 1).float()
        return self.gather(self.ctx, s).float(), acts, self.gather(self.tgt, s, c).float()



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True, help='World model to start from (the one used to collect)')
    p.add_argument('--goals', type=Path, required=True, help='Subgoal file covering the val shards')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=60000)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--reload-every', type=int, default=2000)
    p.add_argument('--min-states', type=int, default=5000, help='Wait until this many train states exist')
    args = p.parse_args()
    device = 'cuda'
    args.out.mkdir(parents=True, exist_ok=True)
    model, info = load_model(args.init, device)
    freeze_for_training(model)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1., s / args.steps))))
    train = Train(args.data, device)
    while train.n < args.min_states:
        print(json.dumps(dict(waiting=True, states=train.n)), flush=True)
        time.sleep(300)
        train.reload()
    val, _ = load_shards(args.data, 'val')
    if not val:
        raise SystemExit(f'no readable val-*.npz shards in {args.data}; collect them with --val-workers >= 1')
    goals = goal_latents(model, args.goals, val['seed'], device)
    goal = torch.stack([goals[int(s)][int(i)] for s, i in zip(val['seed'], val['goal'])])
    true = (torch.from_numpy(val['tgt'][:, :, -1]).to(device).float() - goal[:, None]).square().sum(-1)
    meta = dict(info, onpolicy=str(args.data), init=str(args.init))
    log = open(args.out / 'train-log.jsonl', 'a')
    row = dict(step=0, train_states=train.n, val_states=len(val['seed']), eval=evaluate(model, val, goal, true, device))
    freeze_for_training(model)
    print(json.dumps(row), flush=True)
    log.write(json.dumps(row) + '\n')
    best = row['eval']['regret']
    save_model(args.out / 'model.pt', model, dict(meta, step=0))
    gen = torch.Generator(device).manual_seed(0)
    t0, sums = time.time(), {}
    for step in range(1, args.steps + 1):
        ctx, acts, tgt = train.sample(args.batch, gen)
        per = (rollout(model, ctx, acts, tgt.size(1), grad=True) - tgt).square().mean(-1).mean(0)
        loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        opt.step()
        sched.step()
        for key, v in (('loss', loss.item()), ('h1', per[0].item()), ('h16', per[-1].item()), ('grad', grad)):
            sums[key] = sums.get(key, 0.) + v
        if step % 200 == 0:
            row = dict(step=step, lr=sched.get_last_lr()[0], train_states=train.n,
                       sec_per_step=round((time.time() - t0) / 200, 3), **{k: v / 200 for k, v in sums.items()})
            t0, sums = time.time(), {}
            if step % args.eval_every == 0 or step == args.steps:
                row['eval'] = evaluate(model, val, goal, true, device)
                freeze_for_training(model)
                save_model(args.out / 'latest.pt', model, dict(meta, step=step))
                if row['eval']['regret'] < best:
                    best = row['eval']['regret']
                    save_model(args.out / 'model.pt', model, dict(meta, step=step))
                    row['saved'] = True
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n')
            log.flush()
        if step % args.reload_every == 0 and train.reload():
            print(json.dumps(dict(reloaded=True, train_states=train.n)), flush=True)


if __name__ == '__main__':
    main()
