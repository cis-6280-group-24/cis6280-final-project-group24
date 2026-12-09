#!/usr/bin/env python3
"""Diagnose candidate ranking on on-policy val shards (collect_onpolicy.py with cnt/phi outcomes).

For each world model it reports the official Stage 4 metrics (rollout MSE h1/h4/h16, agree,
regret: does the predictor pick the candidate whose *true* final latent is closest to the
subgoal?) and, separately, what each way of choosing a candidate achieves in the simulator:

  random      expected outcome of one random candidate (= the policy alone)
  sim_cost    candidate whose true final latent is closest to the subgoal (perfect predictor)
  wm_cost     candidate the world model ranks best (the goal planner's choice)
  oracle      candidate with the most boxes, then the highest tower (upper bound)

The gap oracle - random is the most any candidate selector (a planner) could add at these states.
Outcomes: mean boxes in the tower after the 8 s chunk minus before (d_cnt), tower height
(phi), and the fraction of states where the chosen chunk loses a box (drop). sim_cost vs random
measures whether the cost is the right objective; wm_cost vs sim_cost measures the predictor.

    python scripts/wm_rank_eval.py --data runs/wm/w1/new --goals dataset/goals/scripted-val300-every80/goals.npz \
        --models checkpoints/jepa/smwm-c3/model.pt checkpoints/jepa/smwm-c3/pretrain.pt --out runs/wm/w1/new.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.finetune_onpolicy import evaluate, goal_latents, load_shards, rollout
from assignment.training.training.jepa import load_model


def outcomes(val, pick):
    """Mean outcome of the candidate chosen per state (pick: (S,) indices or None for random)."""
    cnt, phi = val['cnt'].astype(np.float64), val['phi'].astype(np.float64)
    cnt0 = val['cnt0'].astype(np.float64)
    if pick is None:
        c, p, drop = cnt.mean(1), phi.mean(1), (cnt < cnt0[:, None]).mean(1)
    else:
        rows = np.arange(len(cnt))
        c, p, drop = cnt[rows, pick], phi[rows, pick], (cnt[rows, pick] < cnt0)
    return dict(d_cnt=round(float((c-cnt0).mean()), 4), phi=round(float(p.mean()), 4),
                drop=round(float(np.mean(drop)), 4))


@torch.no_grad()
def predicted_cost(model, val, goal, device, chunk=256):
    s, k = val['chunks'].shape[:2]
    out = []
    for i in range(0, s, chunk):
        sl = slice(i, min(i+chunk, s))
        n = sl.stop-sl.start
        get = lambda key: torch.from_numpy(val[key][sl]).to(device).float()  # noqa: E731
        ctx, past, chunks = get('ctx'), get('past'), get('chunks')
        acts = torch.cat([past[:, None].expand(-1, k, -1, -1), chunks], 2).flatten(0, 1)
        pred = rollout(model, ctx[:, None].expand(-1, k, -1, -1).flatten(0, 1), acts, chunks.size(2))
        final = pred[:, -1].view(n, k, -1)
        out.append((final-goal[sl][:, None]).square().sum(-1))
    return torch.cat(out)


def spearman_rows(a, b):
    """Mean per-row Spearman correlation between a and b (S, K); rows with ties-only are skipped."""
    rs = []
    for x, y in zip(a, b):
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        rs.append(np.corrcoef(rx, ry)[0, 1])
    return (round(float(np.mean(rs)), 4) if rs else None), len(rs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory with val-*.npz shards')
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--models', type=Path, nargs='+', required=True, help='World models; the first gives goal latents')
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    val, files = load_shards(args.data, 'val')
    if not val:
        raise SystemExit(f'no val shards in {args.data}')
    extra = {}
    for f in files:
        with np.load(f) as d:
            for k in ('cnt0', 'phi0', 'cnt', 'phi'):
                extra.setdefault(k, []).append(d[k])
    val.update({k: np.concatenate(v) for k, v in extra.items()})
    s, k = val['chunks'].shape[:2]
    ref, _ = load_model(args.models[0], device)
    goals = goal_latents(ref, args.goals, val['seed'], device)
    goal = torch.stack([goals[int(a)][int(b)] for a, b in zip(val['seed'], val['goal'])])
    true = (torch.from_numpy(val['tgt'][:, :, -1]).to(device).float()-goal[:, None]).square().sum(-1)
    true_np = true.cpu().numpy()
    oracle = np.array([np.lexsort((-ph, -c.astype(np.int64)))[0] for c, ph in zip(val['cnt'], val['phi'])])
    rho, n_rho = spearman_rows(-true_np, val['phi'])
    report = dict(data=str(args.data), states=int(s), candidates=int(k), scenes=len(set(val['seed'].tolist())),
                  frac_states_with_box_change=round(float((val['cnt'] != val['cnt0'][:, None]).any(1).mean()), 4),
                  frac_states_candidates_differ=round(float(((np.ptp(val['cnt'], 1) > 0) | (np.ptp(val['phi'], 1) > 1e-3)).mean()), 4),
                  selectors=dict(random=outcomes(val, None), sim_cost=outcomes(val, true_np.argmin(1)),
                                 oracle=outcomes(val, oracle)),
                  sim_cost_vs_height_spearman=dict(rho=rho, states=n_rho), models={})
    for path in args.models:
        model, _ = load_model(path, device)
        metrics = evaluate(model, val, goal, true, device)
        cost = predicted_cost(model, val, goal, device).cpu().numpy()
        r, n = spearman_rows(-cost, -true_np)
        report['models'][str(path)] = dict(**metrics, wm_vs_sim_cost_spearman=r,
                                           wm_cost=outcomes(val, cost.argmin(1)))
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == '__main__':
    main()
