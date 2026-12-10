#!/usr/bin/env python3
"""Offline test of a learned box-progress cost for choosing among policy candidates (W1 follow-up).

W1 showed that the goal-distance cost picks candidates no better than random, even with the true
future latent. This script asks whether a small head trained on latents to predict the simulator
outcome (boxes in the tower after the 8 s chunk) would do better. No simulator is needed: it uses
the per-candidate outcomes that collect_onpolicy.py already recorded.

For every state and candidate the features are [current latent, final latent of the chunk]. The
head (ridge regression, or a small MLP) predicts the box count; the selector takes the candidate
with the highest prediction (ties broken by predicted tower height). Heads are trained and tested
with K-fold cross-validation grouped by scene, so no test scene is seen in training.

Selectors reported, per 8 s decision (mean change in boxes, 95% bootstrap CI over scenes):
  random        one random candidate (= the policy alone)
  goal_true     goal-distance cost on the true final latent (perfect predictor)
  goal_wm       goal-distance cost on the world model's predicted final latent (the planner)
  head_true     progress head on the true final latent (perfect predictor)
  head_wm       progress head on the predicted final latent (what a planner could actually do)
  oracle        candidate with the most boxes, then the highest tower

    python scripts/progress_cost_eval.py --data runs/wm/w1/new --goals dataset/goals/scripted-val100-every80/goals.npz \
        --model checkpoints/jepa/smwm-c3/model.pt --out runs/wm/w1/progress_new.json
    # train on another policy's states as well (they are added to every training fold):
    ... --extra-train runs/wm/w1/c1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.finetune_onpolicy import goal_latents, load_shards, rollout
from assignment.training.training.jepa import load_model


def load(root, split='val'):
    val, files = load_shards(root, split)
    if not val:
        raise SystemExit(f'no {split} shards in {root}')
    extra = {}
    for f in files:
        with np.load(f) as d:
            for k in ('cnt0', 'phi0', 'cnt', 'phi'):
                extra.setdefault(k, []).append(d[k])
    val.update({k: np.concatenate(v) for k, v in extra.items()})
    return val


@torch.no_grad()
def predicted_final(model, val, device, chunk=256):
    """World-model prediction of each candidate's final latent, (S, K, D) float32."""
    s, k = val['chunks'].shape[:2]
    out = []
    for i in range(0, s, chunk):
        sl = slice(i, min(i+chunk, s))
        n = sl.stop-sl.start
        get = lambda key: torch.from_numpy(val[key][sl]).to(device).float()  # noqa: E731
        ctx, past, chunks = get('ctx'), get('past'), get('chunks')
        acts = torch.cat([past[:, None].expand(-1, k, -1, -1), chunks], 2).flatten(0, 1)
        pred = rollout(model, ctx[:, None].expand(-1, k, -1, -1).flatten(0, 1), acts, chunks.size(2))
        out.append(pred[:, -1].float().view(n, k, -1).cpu())
    return torch.cat(out).numpy()


def features(now, final):
    """now (S, D), final (S, K, D) -> (S, K, 2D)."""
    return np.concatenate([np.broadcast_to(now[:, None], final.shape), final], -1).astype(np.float32)


def scene_folds(seeds, k, rng):
    """K folds of scene seeds; returns a list of boolean test masks over states."""
    scenes = rng.permutation(np.unique(seeds))
    return [np.isin(seeds, part) for part in np.array_split(scenes, k)]


class Ridge:
    def __init__(self, alpha=1e-2):  # per-sample L2 on standardized features
        self.alpha = alpha

    def fit(self, x, y):
        self.mu, self.sd = x.mean(0), x.std(0)+1e-6
        xs = (x-self.mu)/self.sd
        self.ym = y.mean(0)
        a = xs.T @ xs + self.alpha*len(xs)*np.eye(xs.shape[1])
        self.w = np.linalg.solve(a, xs.T @ (y-self.ym))
        return self

    def predict(self, x):
        return ((x-self.mu)/self.sd) @ self.w + self.ym


class MLP:
    def __init__(self, hidden=256, epochs=30, lr=1e-3, seed=0):
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, seed

    def fit(self, x, y):
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.mu, self.sd = x.mean(0), x.std(0)+1e-6
        self.ym, self.ys = y.mean(0), y.std(0)+1e-6
        xs = torch.from_numpy((x-self.mu)/self.sd).float()
        ys = torch.from_numpy((y-self.ym)/self.ys).float()
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], self.hidden), torch.nn.GELU(),
                                       torch.nn.Dropout(.1), torch.nn.Linear(self.hidden, y.shape[1]))
        opt = torch.optim.AdamW(self.net.parameters(), self.lr, weight_decay=1e-2)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(xs), generator=g).split(512):
                loss = (self.net(xs[idx])-ys[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, x):
        out = self.net(torch.from_numpy((x-self.mu)/self.sd).float()).numpy()
        return out*self.ys + self.ym


def save_head(head, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mu=head.mu.astype(np.float32), sd=head.sd.astype(np.float32), w=head.w.astype(np.float32),
             ym=np.asarray(head.ym, np.float32))


def make_head(kind):
    return Ridge() if kind == 'ridge' else MLP()


def pick_by(pred):
    """pred (S, K, 2) predicted [boxes, height] -> chosen candidate per state (most boxes, then height)."""
    return np.array([np.lexsort((-p[:, 1], -p[:, 0]))[0] for p in pred])


def gains(val, pick):
    """Per-state change in boxes for the chosen candidates (pick None = expected value of a random one)."""
    cnt, cnt0 = val['cnt'].astype(np.float64), val['cnt0'].astype(np.float64)
    if pick is None:
        return cnt.mean(1)-cnt0
    return cnt[np.arange(len(cnt)), pick]-cnt0


def bootstrap(x, seeds, n=2000, seed=0):
    """Mean of x with a 95% CI from resampling scenes."""
    scenes = np.unique(seeds)
    idx = [np.flatnonzero(seeds == s) for s in scenes]
    rng = np.random.default_rng(seed)
    bs = [x[np.concatenate([idx[i] for i in rng.integers(len(scenes), size=len(scenes))])].mean() for _ in range(n)]
    return dict(mean=round(float(x.mean()), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                hi=round(float(np.percentile(bs, 97.5)), 4))


def cross_val_predict(kind, folds, x_true, x_wm, y, extra=None, train_only=False):
    """Out-of-fold predictions on true and predicted latents. Heads train on true latents only.
    train_only: fit one head on `extra` alone and predict every state (no cross-validation)."""
    s, k = y.shape[:2]
    p_true, p_wm = np.zeros((s, k, 2)), np.zeros((s, k, 2))
    if train_only:
        folds = [np.ones(s, bool)]
    for test in folds:
        xs, ys = x_true[~test].reshape(-1, x_true.shape[-1]), y[~test].reshape(-1, 2)
        if extra is not None:
            xs, ys = np.concatenate([xs, extra[0]]), np.concatenate([ys, extra[1]])
        head = make_head(kind).fit(xs, ys)
        p_true[test] = head.predict(x_true[test].reshape(-1, xs.shape[1])).reshape(-1, k, 2)
        p_wm[test] = head.predict(x_wm[test].reshape(-1, xs.shape[1])).reshape(-1, k, 2)
    return p_true, p_wm


def targets(val):
    return np.stack([val['cnt'].astype(np.float32), val['phi'].astype(np.float32)], -1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='W1 shard directory to evaluate on')
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True, help='World model (encoder space of the shards)')
    p.add_argument('--extra-train', type=Path, default=None, help='Another W1 directory added to every training fold')
    p.add_argument('--extra-split', default='val', choices=['val', 'train'], help='Shard split of --extra-train')
    p.add_argument('--train-only', action='store_true', help='Fit heads on --extra-train only and test on all of --data')
    p.add_argument('--heads', nargs='+', default=['ridge', 'mlp'], choices=['ridge', 'mlp'])
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--save-head', type=Path, default=None,
                   help='Also fit one ridge head on all training data (--extra-train with --train-only, else --data '
                        'plus --extra-train) and save it as .npz for evaluate.py --kind progress')
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    if args.train_only and not args.extra_train:
        p.error('--train-only needs --extra-train')

    val = load(args.data)
    model, _ = load_model(args.model, args.device)
    goals = goal_latents(model, args.goals, val['seed'], args.device)
    goal = torch.stack([goals[int(a)][int(b)] for a, b in zip(val['seed'], val['goal'])]).cpu().numpy()
    now = val['ctx'][:, -1].astype(np.float32)
    final_true = val['tgt'][:, :, -1].astype(np.float32)
    final_wm = predicted_final(model, val, args.device)
    x_true, x_wm, y = features(now, final_true), features(now, final_wm), targets(val)
    extra = None
    if args.extra_train:
        ev = load(args.extra_train, args.extra_split)
        extra = (features(ev['ctx'][:, -1].astype(np.float32), ev['tgt'][:, :, -1].astype(np.float32)).reshape(-1, x_true.shape[-1]),
                 targets(ev).reshape(-1, 2))

    if args.save_head:
        xs, ys = (np.empty((0, x_true.shape[-1]), np.float32), np.empty((0, 2), np.float32)) if args.train_only \
            else (x_true.reshape(-1, x_true.shape[-1]), y.reshape(-1, 2))
        if extra is not None:
            xs, ys = np.concatenate([xs, extra[0]]), np.concatenate([ys, extra[1]])
        save_head(Ridge().fit(xs, ys), args.save_head)

    seeds = val['seed']
    oracle = np.array([np.lexsort((-ph, -c.astype(np.int64)))[0] for c, ph in zip(val['cnt'], val['phi'])])
    dist = lambda f: np.square(f-goal[:, None]).sum(-1)  # noqa: E731
    per_state = dict(random=gains(val, None), goal_true=gains(val, dist(final_true).argmin(1)),
                     goal_wm=gains(val, dist(final_wm).argmin(1)), oracle=gains(val, oracle))
    folds = scene_folds(seeds, args.folds, np.random.default_rng(args.seed))
    fit = {}
    for kind in args.heads:
        p_true, p_wm = cross_val_predict(kind, folds, x_true, x_wm, y, extra, args.train_only)
        per_state[f'{kind}_true'] = gains(val, pick_by(p_true))
        per_state[f'{kind}_wm'] = gains(val, pick_by(p_wm))
        fit[kind] = dict(rmse_boxes_true=round(float(np.sqrt(np.mean((p_true[..., 0]-y[..., 0])**2))), 4),
                         rmse_boxes_wm=round(float(np.sqrt(np.mean((p_wm[..., 0]-y[..., 0])**2))), 4))
    differ = np.ptp(val['cnt'], 1) > 0
    report = dict(data=str(args.data), extra_train=str(args.extra_train) if args.extra_train else None, train_only=args.train_only,
                  states=int(len(seeds)), scenes=int(len(np.unique(seeds))), states_candidates_differ=int(differ.sum()),
                  folds=args.folds, fit=fit,
                  selectors={k: bootstrap(v, seeds) for k, v in per_state.items()},
                  vs_random={k: bootstrap(v-per_state['random'], seeds) for k, v in per_state.items() if k != 'random'},
                  on_differ_states={k: round(float((v-per_state['random'])[differ].mean()), 4)
                                    for k, v in per_state.items() if k != 'random'} if differ.any() else {})
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == '__main__':
    main()
