"""Aggregate a world-model study root into tables and comparison figures.

Reads, under <root>/equal-steps and <root>/equal-compute:
  <variant>/launch.json, run.json, train-log.jsonl   (training curves, timing, memory)
  eval-<which>-<split>.json                           (launch evaluate: released + variants)
and <root>/bench/bench.json. Writes to <out> (default <root>/report):

  runs.csv / runs.md        one row per run: steps, training seconds, s/step, peak memory, and the
                            select-split metrics at the screen step and at the last evaluation
  test-<budget>-<which>.csv/.md
                            test-split metrics per model with the difference to the released model
                            (multi-step latent error h1/h4/h16/mean and ranking agree/pairwise/regret)
  curves-<budget>-<metric>.png
                            select-split regret / pairwise / h16 against step (equal steps) or
                            training seconds (equal compute); one small panel per variant, with the
                            self-forcing control in gray in every panel
  test-<budget>-<which>.png dot plots of the test metrics, one panel per metric, variants on the
                            y axis, released model as the dashed reference line
  bench.csv / bench.png     samples/s and peak memory per variant and batch size

Every figure has its CSV next to it.
"""
import csv
import json
import math
from pathlib import Path

BUDGET_DIRS = dict(steps='equal-steps', compute='equal-compute')
TEST_METRICS = ('h1', 'h4', 'h16', 'mean', 'agree', 'pairwise', 'regret')
LOWER_IS_BETTER = {'h1', 'h4', 'h16', 'mean', 'regret'}
CONTROL = 'self'
INK, INK2, GRID, AXIS, ACCENT, REF = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#257de0', '#9a9a9a'


def read_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_md(path, header, rows):
    def fmt(x):
        return f'{x:.4f}' if isinstance(x, float) else ('' if x is None else str(x))
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(fmt(x) for x in r) + ' |' for r in rows]
    path.write_text('\n'.join(lines) + '\n')


def load_runs(root):
    runs = []
    for budget, sub in BUDGET_DIRS.items():
        base = root / sub
        if not base.exists():
            continue
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            rows = read_jsonl(d / 'train-log.jsonl')
            if not rows:
                continue
            launch = json.loads((d / 'launch.json').read_text()) if (d / 'launch.json').exists() else {}
            run = json.loads((d / 'run.json').read_text()) if (d / 'run.json').exists() else {}
            train = [r for r in rows if 'eval' not in r and 'step' in r]
            evals = [r for r in rows if 'eval' in r]
            # train_s at each evaluation: the latest training row at or before that step
            for e in evals:
                before = [t for t in train if t['step'] <= e['step']]
                e['train_s'] = before[-1]['train_s'] if before else 0.
            runs.append(dict(budget=budget, variant=d.name, dir=d, launch=launch, run=run, train=train, evals=evals,
                             final=(d / 'final.pt').exists()))
    return runs


def run_rows(runs):
    header = ['budget', 'variant', 'strategy', 'objective', 'batch', 'steps_done', 'steps_planned', 'train_s',
              'sec_per_step', 'peak_reserved_gib', 'screen_regret', 'screen_pairwise', 'screen_h16',
              'last_eval_step', 'last_regret', 'last_agree', 'last_pairwise', 'last_h1', 'last_h16', 'best_regret',
              'final']
    rows = []
    for r in runs:
        cfg = r['run'].get('run', {})
        cal = (r['run'].get('compute') or {}).get('calibration') or {}
        last_train = r['train'][-1] if r['train'] else {}
        steps = last_train.get('step', 0)
        screen = r['launch'].get('screen_steps')
        se = next((e['eval'] for e in r['evals'] if e['step'] == screen), None)
        le = r['evals'][-1] if r['evals'] else None
        sec = last_train.get('train_s', 0.) / steps if steps else None
        rows.append([r['budget'], r['variant'], cfg.get('strategy'), cfg.get('objective', 'prediction'),
                     cfg.get('batch'), steps, r['launch'].get('extend_steps'), last_train.get('train_s'),
                     sec, cal.get('peak_reserved_gib'),
                     se and se['regret'], se and se['pairwise'], se and se['h16'],
                     le and le['step'], le and le['eval']['regret'], le and le['eval']['agree'],
                     le and le['eval']['pairwise'], le and le['eval']['h1'], le and le['eval']['h16'],
                     min((e['eval']['regret'] for e in r['evals']), default=None), r['final']])
    return header, rows


def test_rows(path):
    data = json.loads(path.read_text())
    res = data['results']
    ref = res.get('released')
    header = ['model', 'strategy', 'step', *TEST_METRICS, *(f'd_{m}' for m in TEST_METRICS)]
    rows = []
    for name, out in res.items():
        deltas = [(out[m] - ref[m]) if ref else None for m in TEST_METRICS]
        rows.append([name, out.get('strategy'), out.get('step'), *(out[m] for m in TEST_METRICS), *deltas])
    return header, rows, data


def style(ax):
    ax.set_facecolor('white')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def plot_curves(plt, runs, budget, metric, out):
    sel = [r for r in runs if r['budget'] == budget and r['evals']]
    if not sel:
        return
    xkey = 'step' if budget == 'steps' else 'train_s'
    xlabel = 'training step' if budget == 'steps' else 'training seconds'
    control = next((r for r in sel if r['variant'] == CONTROL), None)
    cols = min(4, len(sel))
    rows_n = math.ceil(len(sel) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 2.4 * rows_n), sharex=True, sharey=True,
                             squeeze=False)
    table = []
    for ax, r in zip(axes.flat, sel):
        style(ax)
        if control is not None and r is not control:
            ax.plot([e[xkey] for e in control['evals']], [e['eval'][metric] for e in control['evals']],
                    color=REF, linewidth=2, label=f'{CONTROL} (control)')
        ax.plot([e[xkey] for e in r['evals']], [e['eval'][metric] for e in r['evals']], color=ACCENT, linewidth=2,
                marker='o', markersize=4, label=r['variant'])
        ax.set_title(r['variant'], fontsize=9, color=INK, loc='left')
        for e in r['evals']:
            table.append([r['variant'], e['step'], round(e['train_s'], 2), e['eval'][metric]])
    for ax in list(axes.flat)[len(sel):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel(f'select {metric}' + (' (lower better)' if metric in LOWER_IS_BETTER else ' (higher better)'),
                      fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], color=ACCENT, linewidth=2, marker='o', markersize=4, label='variant'),
               plt.Line2D([], [], color=REF, linewidth=2, label=f'{CONTROL} (control)')]
    fig.legend(handles=handles, loc='upper right', frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f'{metric} on the select scenes during training ({BUDGET_DIRS[budget]})', x=.01, ha='left',
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / f'curves-{budget}-{metric}.png', dpi=150)
    plt.close(fig)
    write_csv(out / f'curves-{budget}-{metric}.csv', ['variant', 'step', 'train_s', metric], table)


def plot_test(plt, header, rows, title, path):
    idx = {h: i for i, h in enumerate(header)}
    ref = next((r for r in rows if r[0] == 'released'), None)
    models = [r for r in rows if r[0] != 'released']
    if not models:
        return
    metrics = ('h1', 'h16', 'pairwise', 'agree', 'regret')
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), .35 * len(models) + 1.4), sharey=True)
    y = list(range(len(models)))
    for ax, m in zip(axes, metrics):
        style(ax)
        ax.grid(True, axis='x', color=GRID)
        ax.grid(False, axis='y')
        ax.scatter([r[idx[m]] for r in models], y, s=36, color=ACCENT, edgecolor='white', linewidth=2, zorder=3)
        if ref is not None:
            ax.axvline(ref[idx[m]], color=REF, linestyle='--', linewidth=1.5, zorder=2)
        ax.set_title(m + (' ↓' if m in LOWER_IS_BETTER else ' ↑'), fontsize=9, color=INK, loc='left')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in models], fontsize=8, color=INK)
    axes[0].invert_yaxis()
    fig.suptitle(title + ('  (dashed: released model)' if ref is not None else ''), x=.01, ha='left', fontsize=10,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bench_table(root, out, plt):
    path = root / 'bench' / 'bench.json'
    if not path.exists():
        return
    pts = json.loads(path.read_text())['points'].values()
    header = ['variant', 'batch', 'status', 'sec_per_step', 'samples_per_s', 'peak_alloc_gib', 'peak_reserved_gib',
              'data_gib', 'total_gib', 'windows_per_step', 'sequential_predictor_calls']
    rows = []
    for p in sorted(pts, key=lambda p: (p['variant'], p.get('batch', 0))):
        status = 'oom' if p.get('oom') else 'error' if 'error' in p else 'ok'
        rows.append([p['variant'], p.get('batch'), status, *(p.get(k) for k in header[3:])])
    write_csv(out / 'bench.csv', header, rows)
    write_md(out / 'bench.md', header, rows)
    ok = [r for r in rows if r[2] == 'ok']
    if not ok:
        return
    variants = sorted({r[0] for r in ok})
    fig, axes = plt.subplots(1, 2, figsize=(10, .3 * len(variants) + 2.2), sharey=True)
    for ax, (col, label) in zip(axes, ((4, 'samples per second'), (6, 'peak reserved GiB'))):
        style(ax)
        for i, v in enumerate(variants):
            pts_v = sorted((r for r in ok if r[0] == v), key=lambda r: r[1])
            ax.plot([r[col] for r in pts_v], [i] * len(pts_v), color=GRID, linewidth=2, zorder=1)
            ax.scatter([r[col] for r in pts_v], [i] * len(pts_v), s=[12 + 6 * math.log2(r[1] / 64) ** 2 for r in pts_v],
                       color=ACCENT, edgecolor='white', linewidth=1.5, zorder=2)
            last = pts_v[-1]
            ax.annotate(f'b{last[1]}', (last[col], i), xytext=(5, -3), textcoords='offset points', fontsize=7,
                        color=INK2)
        ax.set_xlabel(label, fontsize=8, color=INK2)
    axes[0].set_yticks(range(len(variants)))
    axes[0].set_yticklabels(variants, fontsize=8, color=INK)
    axes[0].invert_yaxis()
    fig.suptitle('Throughput and memory by batch size (marker size grows with batch; see bench.csv)', x=.01,
                 ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(out / 'bench.png', dpi=150)
    plt.close(fig)


def aggregate(root, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    header, rows = run_rows(runs)
    write_csv(out / 'runs.csv', header, rows)
    write_md(out / 'runs.md', header, rows)
    for budget in BUDGET_DIRS:
        for metric in ('regret', 'pairwise', 'h16'):
            plot_curves(plt, runs, budget, metric, out)
        for path in sorted((root / BUDGET_DIRS[budget]).glob('eval-*.json')) if (root / BUDGET_DIRS[budget]).exists() \
                else []:
            th, tr, data = test_rows(path)
            stem = f'test-{budget}-{path.stem[len("eval-"):]}'
            write_csv(out / f'{stem}.csv', th, tr)
            write_md(out / f'{stem}.md', th, tr)
            plot_test(plt, th, tr, f'{BUDGET_DIRS[budget]}, {path.stem}: {data["states"]} states, '
                      f'{len(data["scenes"])} scenes', out / f'{stem}.png')
    bench_table(root, out, plt)
    print(f'wrote {out}: {len(runs)} runs')
