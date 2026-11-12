#!/usr/bin/env python3
"""Paired comparison of evaluate.py reports on the same scenes and policy seeds.

Each method is NAME=report.json[,report2.json,...] (one report per sample seed is merged).
The first method is the reference: for every other method, episodes are paired on
(scene_seed, sample_seed) and the mean difference in peak stacked boxes gets a paired
bootstrap 95% CI and a per-episode win/tie/loss count.

    python scripts/compare_evals.py baseline=runs/a.json,runs/a.sample2.json mppi=runs/b.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(spec):
    name, _, paths = spec.partition('=')
    if not paths:
        raise SystemExit(f'expected NAME=report.json[,...], got {spec!r}')
    episodes, configs = {}, []
    for path in paths.split(','):
        report = json.loads(Path(path).read_text())
        configs.append(dict(kind=report['kind'], config=report['config'], code=report.get('code')))
        for ep in report['episodes']:
            episodes[(ep['scene_seed'], report.get('sample_seed', 0))] = ep
    return name, episodes, configs


def row(name, eps, target):
    placed = np.array([e['max_placed'] for e in eps])
    cells = [f'{np.mean(placed >= k):.1%}' for k in range(1, target+1)]
    grasp = np.mean([e['grasp_steps'] > 0 for e in eps])
    agent_s = np.mean([e.get('agent_s', np.nan) for e in eps])
    return f"| {name} | {len(eps)} | {' | '.join(cells)} | {grasp:.1%} | **{placed.mean():.3f}** | {agent_s:.0f} |"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('methods', nargs='+', help='NAME=report.json[,report.json...]; the first is the reference')
    p.add_argument('--target', type=int, default=4)
    p.add_argument('--resamples', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    methods = [load(m) for m in args.methods]
    common = set.intersection(*(set(eps) for _, eps, _ in methods))
    if not common:
        raise SystemExit('the reports share no (scene_seed, sample_seed) episodes')
    keys = sorted(common)
    dropped = {name: len(eps)-len(common) for name, eps, _ in methods if len(eps) != len(common)}
    print(f'Paired episodes: {len(keys)} ({len({k[0] for k in keys})} scenes x '
          f'{len({k[1] for k in keys})} sample seeds)' + (f'; unpaired episodes dropped: {dropped}' if dropped else ''))
    print()
    hdr = ' | '.join(f'>={k}' if k < args.target else str(k) for k in range(1, args.target+1))
    print(f'| Method | Episodes | {hdr} | Grasp | Mean boxes | Planning s/episode |')
    print('|' + '---|'*(args.target+5))
    for name, eps, _ in methods:
        print(row(name, [eps[k] for k in keys], args.target))
    print()
    ref_name, ref, _ = methods[0]
    base = np.array([ref[k]['max_placed'] for k in keys], float)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(keys), (args.resamples, len(keys)))
    print(f'| Method vs {ref_name} | Mean diff (boxes) | 95% bootstrap CI | Win / tie / loss | Time ratio |')
    print('|---|---|---|---|---|')
    ref_t = np.mean([ref[k].get('agent_s', np.nan) for k in keys])
    for name, eps, _ in methods[1:]:
        other = np.array([eps[k]['max_placed'] for k in keys], float)
        diff = other-base
        boot = diff[idx].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        t = np.mean([eps[k].get('agent_s', np.nan) for k in keys])
        print(f'| {name} | {diff.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | '
              f'{int((diff > 0).sum())} / {int((diff == 0).sum())} / {int((diff < 0).sum())} | {t/ref_t:.2f}x |')
    print()
    for name, _, configs in methods:
        seen = {json.dumps(c, sort_keys=True) for c in configs}
        print(f'- {name}: ' + '; '.join(seen))


if __name__ == '__main__':
    main()
