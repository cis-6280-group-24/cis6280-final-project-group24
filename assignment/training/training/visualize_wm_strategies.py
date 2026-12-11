"""Figures comparing world models on the same held-out on-policy states.

Writes to --out (never overwriting an existing directory):

  error_by_horizon.png    latent MSE at each open-loop rollout step, mean over states with a 95%
                          bootstrap band (over states), one line per model
  latent_trajectories.png predicted vs actual latent trajectories for a few example states,
                          projected onto the first two principal components of the actual
                          latents; the candidate shown is the truly best one for each state
  ranking_scatter.png     predicted vs true subgoal distance of every candidate, z-scored within
                          its state (so only the ranking matters), one panel per model
  ranking_summary.png     pairwise ranking accuracy and top-1 agreement with 95% bootstrap
                          intervals; the dashed line is chance
  *.csv                   the data behind every figure (table view)
  figures.json            settings, scenes and summary numbers

Model colors follow the order of --model (fixed per entity; at most 8 models). The actual latents
are drawn in ink, never in a series color.

Example:
  python -m assignment.training.training.visualize_wm_strategies \
    --data dataset/onpolicy-smwm-c3 --goals dataset/goals/scripted-val300-every80/goals.npz \
    --model released=checkpoints/jepa/smwm-c3/model.pt --model teacher=runs/wm/teacher/final.pt \
    --model self=runs/wm/self/final.pt --model diffusion=runs/wm/diffusion/final.pt --out runs/wm/figures
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.evaluate_wm_strategies import load_models, parse_model, resolve_test_fraction
from assignment.training.training.finetune_onpolicy import val_rollouts
from assignment.training.training.train_wm_strategies import PARTS, prepare_val

# Reference categorical palette (validated: CVD separation and normal-vision floor pass on white;
# four hues sit below 3:1 contrast, so every series is labelled and every figure has a CSV).
SERIES = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
INK, INK2, GRID, AXIS, SURFACE = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#ffffff'


@torch.no_grad()
def collect(model, val, goal, true, device, examples, chunk=256):
    """Per-state step errors (S, H), predicted final costs (S, K), and for each example state the
    predicted trajectory (H, D) of its truly best candidate."""
    best = true.argmin(1).cpu().numpy()
    err, cost, traj = [], [], {}
    for sl, pred, tgt in val_rollouts(model, val, device, chunk=chunk):
        err.append((pred - tgt).square().mean(-1).mean(1).cpu())
        cost.append((pred[:, :, -1] - goal[sl][:, None]).square().sum(-1).cpu())
        for e in examples:
            if sl.start <= e < sl.stop:
                traj[e] = pred[e - sl.start, best[e]].float().cpu().numpy()
    return dict(err=torch.cat(err).numpy(), cost=torch.cat(cost).numpy(), traj=traj)


def bootstrap(values, reps=1000, seed=0):
    """Mean over axis 0 with a 95% percentile interval from resampling rows (states)."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(values), size=(reps, len(values)))
    means = values[idx].mean(1)
    return values.mean(0), np.percentile(means, 2.5, 0), np.percentile(means, 97.5, 0)


def per_state_ranking(pred_cost, true):
    """Per-state pairwise accuracy (pairs with distinct true costs) and top-1 agreement."""
    dt = true[:, :, None] - true[:, None]
    dp = pred_cost[:, :, None] - pred_cost[:, None]
    upper = np.triu(np.ones(dt.shape[1:], bool), 1)
    valid = (dt != 0) & upper
    pairwise = ((dt * dp > 0) & valid).sum((1, 2)) / np.maximum(valid.sum((1, 2)), 1)
    top1 = (pred_cost.argmin(1) == true.argmin(1)).astype(float)
    return pairwise, top1


def zscore_rows(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def pca_basis(points):
    mean = points.mean(0)
    _, _, vt = np.linalg.svd(points - mean, full_matrices=False)
    return mean, vt[:2]


def pick_examples(val, true, count, seed):
    """Example states from distinct scenes, chosen reproducibly."""
    rng = np.random.default_rng(seed)
    order, seen, out = rng.permutation(len(val['seed'])), set(), []
    for i in order:
        s = int(val['seed'][i])
        if s not in seen:
            seen.add(s)
            out.append(int(i))
        if len(out) == count:
            break
    return sorted(out)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def plot_error(plt, names, results, out):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    style(ax)
    rows, ends = [], []
    for i, name in enumerate(names):
        mean, lo, hi = bootstrap(results[name]['err'])
        steps = np.arange(1, len(mean) + 1)
        ax.fill_between(steps, lo, hi, color=SERIES[i], alpha=.15, linewidth=0)
        ax.plot(steps, mean, color=SERIES[i], linewidth=2, label=name, solid_capstyle='round')
        rows += [(name, int(s), float(m), float(a), float(b)) for s, m, a, b in zip(steps, mean, lo, hi)]
        ends.append((float(mean[-1]), name, i))
    ax.set_xlabel('Rollout step (action blocks after the real context)')
    ax.set_ylabel('Latent MSE per dimension')
    ax.set_xticks(np.arange(1, len(mean) + 1))
    ax.set_xlim(.8, len(mean) + (2.8 if len(names) <= 4 else .2))
    ax.set_ylim(bottom=0)
    if len(names) <= 4:  # direct labels in ink at the colored line ends, spread apart in screen space
        ends.sort()
        lo_, hi_ = ax.get_ylim()
        gap, placed = .045 * (hi_ - lo_), []
        for y, name, _ in ends:
            y = max([y] + [q + gap for q in placed])
            placed.append(y)
        shift = max(0., placed[-1] - (hi_ - gap / 2))  # keep the top label inside the axes
        for (_, name, _), y in zip(ends, placed):
            ax.annotate(name, (len(mean), y - shift), xytext=(6, 0), textcoords='offset points', va='center',
                        fontsize=9, color=INK)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), frameon=False, fontsize=9, labelcolor=INK,
              ncol=min(4, len(names)), borderaxespad=0)
    fig.suptitle('Open-loop prediction error across the horizon (mean over states, 95% bootstrap band)',
                 fontsize=10, color=INK, x=.01, ha='left')
    fig.tight_layout()
    fig.savefig(out / 'error_by_horizon.png', facecolor=SURFACE)
    plt.close(fig)
    write_csv(out / 'error_by_horizon.csv', ('model', 'step', 'mse', 'ci_low', 'ci_high'), rows)


def plot_trajectories(plt, names, results, val, goal, examples, out):
    actual = {e: np.concatenate([val['ctx'][e].astype(np.float32),
                                 val['tgt'][e, results['_best'][e]].astype(np.float32)]) for e in examples}
    goals = {e: goal[e].cpu().numpy() for e in examples}
    mean, basis = pca_basis(np.concatenate([np.concatenate(list(actual.values())), np.stack(list(goals.values()))]))

    def proj(x):
        return (np.asarray(x) - mean) @ basis.T

    cols = min(len(examples), 4)
    rws = -(-len(examples) // cols)
    fig, axes = plt.subplots(rws, cols, figsize=(3.6 * cols, 3.4 * rws + .6), dpi=150, squeeze=False)
    rows, c = [], val['ctx'].shape[1]
    for ax, e in zip(axes.flat, examples):
        style(ax)
        a = proj(actual[e])
        ax.plot(a[c - 1:, 0], a[c - 1:, 1], color=INK, linewidth=2, marker='o', markersize=4, zorder=3,
                label='actual')
        ax.plot(a[:c, 0], a[:c, 1], color=INK, linewidth=1, linestyle=':', marker='o', markersize=5,
                markerfacecolor=SURFACE, zorder=3, label='real context')
        for i, name in enumerate(names):
            p = np.concatenate([a[c - 1:c], proj(results[name]['traj'][e])])
            ax.plot(p[:, 0], p[:, 1], color=SERIES[i], linewidth=2, marker='o', markersize=3, zorder=2, label=name)
            rows += [(name, int(val['seed'][e]), int(val['step'][e]), h + 1, float(x), float(y))
                     for h, (x, y) in enumerate(p[1:])]
        g = proj(goals[e])
        ax.plot(g[0], g[1], marker='*', markersize=12, color=INK, markerfacecolor=SURFACE, linestyle='none',
                zorder=4, label='subgoal')
        rows += [('actual', int(val['seed'][e]), int(val['step'][e]), h - c + 1, float(x), float(y))
                 for h, (x, y) in enumerate(a)]
        ax.set_title(f'scene {int(val["seed"][e])}, step {int(val["step"][e])}', fontsize=9, color=INK2, loc='left')
        ax.set_xlabel('PC 1')
        ax.set_ylabel('PC 2')
    for ax in list(axes.flat)[len(examples):]:
        ax.axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle('Predicted vs actual latent trajectories (truly best candidate; first two PCs of actual latents)',
                 fontsize=10, color=INK, x=.01, ha='left', y=.99)
    top = 1 - .75 / fig.get_size_inches()[1]  # room for the title and one legend row
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.01, top + .02), ncol=len(labels), frameon=False,
               fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, top - .04))
    fig.savefig(out / 'latent_trajectories.png', facecolor=SURFACE)
    plt.close(fig)
    write_csv(out / 'latent_trajectories.csv', ('series', 'scene', 'state_step', 'rollout_step', 'pc1', 'pc2'), rows)


def plot_ranking(plt, names, results, true, max_points, seed, out):
    t = true.cpu().numpy()
    tz = zscore_rows(t)
    cols = min(len(names), 4)
    rws = -(-len(names) // cols)
    fig, axes = plt.subplots(rws, cols, figsize=(3.4 * cols, 3.3 * rws + .4), dpi=150, squeeze=False,
                             sharex=True, sharey=True)
    rng = np.random.default_rng(seed)
    flat = np.arange(tz.size)
    shown = np.sort(rng.choice(flat, size=min(max_points, tz.size), replace=False))
    rows, summary = [], {}
    for i, (ax, name) in enumerate(zip(axes.flat, names)):
        style(ax)
        pz = zscore_rows(results[name]['cost'])
        x, y = tz.ravel()[shown], pz.ravel()[shown]
        ax.plot([-2.5, 2.5], [-2.5, 2.5], color=AXIS, linewidth=1, linestyle='--', zorder=1)
        ax.scatter(x, y, s=6, color=SERIES[i], alpha=.35, linewidths=0, zorder=2)
        rho = spearman(tz.ravel(), pz.ravel())
        pair, top1 = per_state_ranking(results[name]['cost'], t)
        summary[name] = dict(spearman_pooled=rho, pairwise=bootstrap(pair), top1=bootstrap(top1))
        ax.set_title(name, fontsize=10, color=INK, loc='left')
        ax.text(.03, .97, f'Spearman ρ {rho:.2f}\npairwise {pair.mean():.3f}', transform=ax.transAxes, va='top',
                fontsize=8, color=INK2)
        rows += [(name, float(a), float(b)) for a, b in zip(x, y)]
    for ax in list(axes.flat)[len(names):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('True subgoal distance (z within state)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Predicted (z within state)')
    fig.suptitle(f'Predicted vs true candidate ranking ({len(shown)} of {tz.size} candidates shown; dashed = perfect)',
                 fontsize=10, color=INK, x=.01, ha='left')
    fig.tight_layout()
    fig.savefig(out / 'ranking_scatter.png', facecolor=SURFACE)
    plt.close(fig)
    write_csv(out / 'ranking_scatter.csv', ('model', 'true_z', 'predicted_z'), rows)

    fig, axes = plt.subplots(1, 2, figsize=(9, .5 * len(names) + 1.6), dpi=150, sharey=True)
    ys = np.arange(len(names))[::-1]
    for ax, key, title, chance in ((axes[0], 'pairwise', 'Pairwise ranking accuracy', .5),
                                   (axes[1], 'top1', 'Top-1 agreement', 1 / t.shape[1])):
        style(ax)
        ax.grid(True, axis='x', color=GRID)
        ax.grid(False, axis='y')
        ax.axvline(chance, color=AXIS, linestyle='--', linewidth=1)
        for i, (y, name) in enumerate(zip(ys, names)):
            m, lo, hi = summary[name][key]
            ax.plot([lo, hi], [y, y], color=SERIES[i], linewidth=2, solid_capstyle='round')
            ax.plot(m, y, marker='o', markersize=7, color=SERIES[i], markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(f'{m:.3f}', (hi, y), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8,
                        color=INK)
        ax.set_title(title + f' (dashed: chance {chance:.2f})', fontsize=10, color=INK, loc='left')
        ax.set_xlim(min(chance, min(summary[n][key][1] for n in names)) - .03,
                    min(1.02, max(summary[n][key][2] for n in names) + .08))
    axes[0].set_yticks(ys, names)
    axes[0].tick_params(axis='y', colors=INK)
    fig.tight_layout()
    fig.savefig(out / 'ranking_summary.png', facecolor=SURFACE)
    plt.close(fig)
    write_csv(out / 'ranking_summary.csv',
              ('model', 'pairwise', 'pairwise_low', 'pairwise_high', 'top1', 'top1_low', 'top1_high', 'spearman_pooled'),
              [(n, *map(float, summary[n]['pairwise']), *map(float, summary[n]['top1']), summary[n]['spearman_pooled'])
               for n in names])
    return {n: dict(spearman_pooled=s['spearman_pooled'], pairwise=float(s['pairwise'][0]), top1=float(s['top1'][0]))
            for n, s in summary.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--model', type=parse_model, action='append', required=True, metavar='NAME=PATH')
    p.add_argument('--split', choices=PARTS, default='test')
    p.add_argument('--test-fraction', type=float, default=None)
    p.add_argument('--examples', type=int, default=4, help='Example states for the trajectory figure')
    p.add_argument('--max-points', type=int, default=4000, help='Candidates drawn per ranking panel')
    p.add_argument('--seed', type=int, default=0, help='Example and point selection, bootstrap')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--precision', choices=('auto', 'fp32'), default='auto')
    p.add_argument('--mmap-data', action='store_true')
    p.add_argument('--eval-chunk', type=int, default=256)
    args = p.parse_args(argv)
    if args.eval_chunk < 1:
        p.error('--eval-chunk must be positive')
    if args.precision == 'fp32':
        from assignment.training.training import jepa
        jepa.AMP_OVERRIDE = torch.float32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if len(args.model) > len(SERIES):
        p.error(f'at most {len(SERIES)} models per figure (one fixed color each); split them into several runs')
    if len({n for n, _ in args.model}) != len(args.model):
        p.error('model names must be unique')
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; figures are never overwritten')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    loaded = load_models(args.model)
    fraction = resolve_test_fraction(loaded, args.test_fraction)
    results, val = {}, None
    for name, path, model, _ in loaded:
        model = model.to(args.device)
        if val is None:
            val, goal, true = prepare_val(model, args.data, args.goals, args.device, args.split, fraction, mapped=args.mmap_data)
            examples = pick_examples(val, true, args.examples, args.seed)
        results[name] = collect(model, val, goal, true, args.device, examples, chunk=args.eval_chunk)
        model.cpu()
    names = [n for n, _ in args.model]
    results['_best'] = true.argmin(1).cpu().numpy()
    args.out.mkdir(parents=True)
    plot_error(plt, names, results, args.out)
    plot_trajectories(plt, names, results, val, goal, examples, args.out)
    ranking = plot_ranking(plt, names, results, true, args.max_points, args.seed, args.out)
    (args.out / 'figures.json').write_text(json.dumps(dict(
        data=str(args.data), split=args.split, test_fraction=fraction, states=len(val['seed']),
        scenes=sorted(set(int(s) for s in val['seed'])), models={n: str(p) for n, p in args.model},
        colors=dict(zip(names, SERIES)), examples=[dict(scene=int(val['seed'][e]), step=int(val['step'][e]))
                                                     for e in examples],
        error_mean={n: float(results[n]['err'].mean()) for n in names}, ranking=ranking), indent=1))
    print(args.out)


if __name__ == '__main__':
    main()
