"""Consolidate every screening variant of a (recovered + locally continued) study into CSV tables and figures.

    python -m scripts.wm_experiments.consolidate --root runs/wm-local [--report REPORT/metrics.json] [--out DIR]

Sources (nothing is retrained or re-evaluated here):
  equal-steps/<v>/{train-log-*.jsonl, console-*.log}   training rows and select-split evaluation rows. Files that
                                                       exist in colab-original/ are T4 (Colab); the rest are local.
  equal-steps/<v>/{invocation-*.json, provenance.json} hardware of every invocation
  recovery/orphans/<v>/*.json                          receipts whose .pt was lost; their metrics are still valid
  recovery/RECOVERY.json                               file hashes (used to decide which GPU produced screen.pt)
  --report                                             a FRESH `colab evaluate --split select` metrics.json: when
                                                       given it supplies the headline numbers for all models
                                                       (same code, same machine); logged values stay as logged_*.

Tables (out/tables): screening.csv (+ .md), per_step_mse.csv, selection_over_training.csv, training_curves.csv,
equal_compute_<gpu>.csv (only if such a group exists; never mixed with other hardware).
Figures (out/figures): screening_metrics, per_step_mse, selection_over_training, training_curves, ranking_diagnosis.

Read the hardware columns before comparing anything: `hardware` lists every GPU that contributed training steps,
`screen_origin` the GPU that produced the 1,000-step weights. Training seconds are NOT comparable across GPUs, and
equal-compute tables are hardware-specific by construction.
"""
import argparse
import csv
import json
import math
from pathlib import Path

LOWER = {'h1', 'h4', 'h16', 'mean', 'regret'}
METRICS = ('h1', 'h4', 'h16', 'mean', 'agree', 'pairwise', 'regret')
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
# validated categorical slots (dataviz reference palette), one per strategy family
FAMILY_COLOR = dict(self='#257de0', teacher='#f47230', scheduled='#00b894', diffusion='#6a4ce2',
                    horizon='#008a17', ranking='#ec4647')
HW_MARKER = {'T4': 'o', '5090': 's', 'T4+5090': 'D'}


def short_gpu(name):
    return 'T4' if 'T4' in name else '5090' if '5090' in name else name


def family(name):
    if 'rank' in name or 'combined' in name:
        return 'ranking'
    if 'hlinear' in name or 'hfinal' in name:
        return 'horizon'
    for f in ('scheduled', 'teacher', 'diffusion'):
        if name.startswith(f):
            return f
    return 'self'


def parse_rows(path):
    rows = []
    for line in Path(path).read_text(errors='replace').splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if 'step' in r and ('eval' in r or 'loss' in r):
                rows.append(r)
    return rows


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def collect_group(root, group, screen_steps, manifest):
    base = root / group
    orig = root / 'colab-original' / group
    out = {}
    for vdir in sorted(p for p in base.iterdir() if p.is_dir()):
        v = vdir.name
        orig_files = {p.name for p in (orig / v).glob('*')} if (orig / v).exists() else set()
        rows, seen = [], set()
        for f in sorted(list(vdir.glob('train-log-*.jsonl')) + list(vdir.glob('console-*.log'))):
            origin = 'colab' if f.name in orig_files else 'local'
            for r in parse_rows(f):
                key = (origin, json.dumps(r, sort_keys=True))
                if key not in seen:
                    seen.add(key)
                    rows.append(dict(r, origin=origin))
        inv = []
        for f in sorted(vdir.glob('invocation-*.json')):
            d = json.loads(f.read_text())
            inv.append((('colab' if f.name in orig_files else 'local'), short_gpu(d['hardware']['gpu']), d))
        prov = json.loads((vdir / 'provenance.json').read_text()) if (vdir / 'provenance.json').exists() else {}
        gpus = {g for _, g, _ in inv} | ({short_gpu(g) for g in prov.get('hardware', [])} if not inv else set())
        # orphan receipts still carry the metrics of a lost resume state
        orphan_metrics = []
        for f in sorted((root / 'recovery' / 'orphans' / v).glob('*.json')) if (root / 'recovery' / 'orphans' / v).exists() else []:
            try:
                r = json.loads(f.read_text())
                if r.get('metrics'):
                    orphan_metrics.append(r['metrics'])
            except ValueError:
                pass
        receipts = []
        for f in sorted((vdir / 'resume').glob('step-*.json')) if (vdir / 'resume').exists() else []:
            try:
                r = json.loads(f.read_text())
                if r.get('metrics'):
                    receipts.append(r['metrics'])
            except ValueError:
                pass
        origin_of_screen = None
        screen = vdir / 'screen.pt'
        if screen.exists():
            from assignment.training.training.durable_checkpoint import sha256
            digest = sha256(screen)
            hit = [k for k in (f'{group}/{v}/screen.pt', f'{group}/{v}/latest.pt') if manifest.get(k) == digest]
            derived_from_colab = any(str(d).startswith('screen.pt') for d in prov.get('derived', []))
            origin_of_screen = 'T4 (Colab)' if prov and (hit or derived_from_colab) else 'local'
            if origin_of_screen == 'T4 (Colab)':
                origin_of_screen = 'T4'
            else:
                origin_of_screen = next((g for o, g, _ in inv if o == 'local'), 'local')
        out[v] = dict(dir=vdir, rows=rows, invocations=inv, gpus=gpus, prov=prov, orphan_metrics=orphan_metrics,
                      receipt_metrics=receipts, screen_origin=origin_of_screen, has_screen=screen.exists(),
                      has_final=(vdir / 'final.pt').exists())
    return out


def eval_at(rec, step, prefer_origin=None):
    cands = [r for r in rec['rows'] if 'eval' in r and r['step'] == step]
    if prefer_origin:
        pref = [r for r in cands if r['origin'] == prefer_origin]
        cands = pref or cands
    if cands:
        return dict(cands[0]['eval']), 'training log'
    for m in rec['receipt_metrics'] + rec['orphan_metrics']:
        if m.get('step') == step:
            return dict(m), 'receipt'
    return None, None


def build_table(root, group, screen_steps, report=None):
    from scripts.wm_experiments.suites import VARIANTS
    from scripts.wm_experiments import colab
    rec_path = root / 'recovery' / 'RECOVERY.json'
    manifest = json.loads(rec_path.read_text()).get('files_sha256', {}) if rec_path.exists() else {}
    manifest = {k: v for k, v in manifest.items()}
    data = collect_group(root, group, screen_steps, manifest)
    batch_of = {n: b for b, names in colab.BATCHES.items() for n in names}
    released = None
    for rec in data.values():
        e, _ = eval_at(rec, 0)
        if e:
            released = e
            break
    if report:
        released = report['results'].get('released', released)
    self_windows = None
    rows, per_step, over_time, curves = [], [], [], []
    for name, rec in data.items():
        prefer = 'colab' if rec['screen_origin'] == 'T4' else 'local'
        logged, src = eval_at(rec, screen_steps, prefer)
        metrics, source = (logged, src)
        if report and name in report['results']:
            metrics, source = report['results'][name], 'fresh report'
        train = [r for r in rec['rows'] if 'eval' not in r]
        evals = [r for r in rec['rows'] if 'eval' in r]
        steps = max([r['step'] for r in train] + [screen_steps if rec['has_screen'] else 0])
        train_s = max([r.get('train_s', 0.) for r in train], default=None)
        windows = seq = None
        try:
            from assignment.training.training import train_wm_strategies as T
            args = T.build_parser().parse_args([*VARIANTS[name].argv(), *colab.common(colab.read_config(root)),
                                                '--steps', '5000', '--out', 'x'])
            prof = T.compute_profile(args)
            windows, seq = prof['windows_per_step'], prof['sequential_predictor_calls']
        except Exception:
            pass
        if name == 'self':
            self_windows = windows
        hw = '+'.join(sorted(rec['gpus'], key=lambda g: ('T4', '5090').index(g) if g in ('T4', '5090') else 9)) or 'unknown'
        best = min(([0, released['regret']] if released else [0, math.inf],
                    *([r['step'], r['eval']['regret']] for r in evals)), key=lambda x: x[1])
        row = dict(variant=name, group=group, batch=batch_of.get(name, '-'), family=family(name),
                   strategy=VARIANTS[name].strategy if name in VARIANTS else '?', hardware=hw,
                   screen_origin=rec['screen_origin'], steps=steps, source=source,
                   train_s=train_s, sec_per_step=(train_s / steps if train_s and steps else None),
                   windows_per_step=windows, sequential_calls=seq, best_eval_step=best[0], best_eval_regret=best[1])
        for m in METRICS:
            row[m] = metrics[m] if metrics else None
            row['d_released_' + m] = (metrics[m] - released[m]) if metrics and released else None
        row['logged_regret'] = logged['regret'] if logged else None
        rows.append(row)
        if metrics and 'per_step' in metrics:
            per_step.append([name, hw, *metrics['per_step']])
        for r in evals:
            over_time.append([name, r['origin'], r['step'], *[r['eval'][m] for m in METRICS]])
        for r in train:
            curves.append([name, r['origin'], r['step'], r.get('loss'), r.get('pred_loss'), r.get('rank_loss'),
                           r.get('grad'), r.get('h1'), r.get('hlast'), r.get('lr'), r.get('prob'), r.get('train_s')])
    for row in rows:
        row['cost_vs_self'] = (row['windows_per_step'] / self_windows) if row['windows_per_step'] and self_windows else None
        row['d_self_regret'] = None
    selfrow = next((r for r in rows if r['variant'] == 'self' and r['regret'] is not None), None)
    for row in rows:
        if selfrow and row['regret'] is not None:
            row['d_self_regret'] = row['regret'] - selfrow['regret']
    return dict(rows=rows, per_step=per_step, over_time=over_time, curves=curves, released=released, data=data)


COLUMNS = ['variant', 'group', 'batch', 'family', 'strategy', 'hardware', 'screen_origin', 'steps', 'source', *METRICS,
           *['d_released_' + m for m in METRICS], 'd_self_regret', 'best_eval_step', 'best_eval_regret', 'train_s',
           'sec_per_step', 'windows_per_step', 'sequential_calls', 'cost_vs_self', 'logged_regret']


def write_tables(out, name, t, horizon=16):
    rows = [[r.get(c) for c in COLUMNS] for r in t['rows']]
    rel = t['released']
    if rel:
        rows.insert(0, ['released (step 0)', name, '-', 'baseline', 'released', '-', '-', 0, 'training log step 0',
                        *[rel[m] for m in METRICS], *[0.] * len(METRICS), None, 0, rel['regret'], None, None, None,
                        None, None, rel['regret']])
    write_csv(out / 'tables' / f'{name}.csv', COLUMNS, rows)
    lines = ['| ' + ' | '.join(COLUMNS[:16]) + ' |', '|' + '---|' * 16]
    for r in rows:
        lines.append('| ' + ' | '.join('' if x is None else (f'{x:.4f}' if isinstance(x, float) else str(x)) for x in r[:16]) + ' |')
    (out / 'tables' / f'{name}.md').write_text('\n'.join(lines) + '\n')
    steps_hdr = [f'h{i}' for i in range(1, horizon + 1)]
    ps = ([['released (step 0)', 'released', *rel['per_step']]] if rel and 'per_step' in rel else []) + t['per_step']
    write_csv(out / 'tables' / f'{name}_per_step_mse.csv', ['variant', 'hardware', *steps_hdr], ps)
    write_csv(out / 'tables' / f'{name}_selection_over_training.csv', ['variant', 'origin', 'step', *METRICS], t['over_time'])
    write_csv(out / 'tables' / f'{name}_training_curves.csv',
              ['variant', 'origin', 'step', 'loss', 'pred_loss', 'rank_loss', 'grad_norm', 'h1_train', 'hlast_train',
               'lr', 'scheduled_prob', 'train_s'], t['curves'])


# ------------------------------------------------------------------------------------------------ figures
def style(ax):
    ax.set_facecolor('white')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def legend_handles(plt, rows):
    from matplotlib.lines import Line2D
    fams = sorted({r['family'] for r in rows})
    hws = sorted({r['hardware'] for r in rows})
    h = [Line2D([], [], marker='o', ls='', color=FAMILY_COLOR[f], markeredgecolor=INK, label=f) for f in fams]
    h += [Line2D([], [], marker=HW_MARKER.get(w, 'o'), ls='', color='white', markeredgecolor=INK, label=f'trained on {w}') for w in hws]
    return h


def fig_metrics(plt, t, name, out):
    rows = [r for r in t['rows'] if r['regret'] is not None]
    if not rows:
        return
    rows.sort(key=lambda r: r['regret'])
    rel = t['released']
    fig, axes = plt.subplots(1, len(METRICS), figsize=(2.0 * len(METRICS) + 3, .38 * len(rows) + 2), sharey=True)
    for ax, m in zip(axes, METRICS):
        style(ax)
        for i, r in enumerate(rows):
            ax.scatter(r[m], i, s=46, color=FAMILY_COLOR[r['family']], edgecolor=INK, linewidth=.7,
                       marker=HW_MARKER.get(r['hardware'], 'o'), zorder=3)
        if rel:
            ax.axvline(rel[m], color=INK2, ls='--', lw=1.2)
        ax.set_title(m + (' (lower better)' if m in LOWER else ' (higher better)'), fontsize=8, color=INK)
        if m in ('h1', 'h4', 'h16', 'mean'):
            ax.set_xscale('log')
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r['variant'] for r in rows], fontsize=8, color=INK)
    axes[0].invert_yaxis()
    fig.legend(handles=legend_handles(plt, rows), loc='lower center', ncol=5, fontsize=7, frameon=False)
    fig.suptitle(f'Select-split metrics at the screening step, {name} (dashed = released model, step 0)', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(out / 'figures' / f'{name}_screening_metrics.png', dpi=200)
    plt.close(fig)


def fig_per_step(plt, t, name, out):
    if not t['per_step']:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    style(ax)
    rel = t['released']
    xs = list(range(1, len(t['per_step'][0]) - 1))
    for v, hw, *ys in t['per_step']:
        ax.plot(xs, ys, color=FAMILY_COLOR[family(v)], lw=1.6, marker=HW_MARKER.get(hw, 'o'), ms=3.5,
                markeredgecolor=INK, markeredgewidth=.4, label=v)
    if rel and 'per_step' in rel:
        ax.plot(xs, rel['per_step'], color=INK, lw=2.2, ls='--', label='released (step 0)')
    ax.set_yscale('log')
    ax.set_xlabel('rollout step', color=INK2)
    ax.set_ylabel('latent MSE vs encoder latent (select split)', color=INK2)
    ax.set_title(f'Open-loop prediction error per rollout step, {name}', fontsize=10, color=INK)
    ax.legend(fontsize=6.5, ncol=2, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / 'figures' / f'{name}_per_step_mse.png', dpi=200)
    plt.close(fig)


def fig_over_time(plt, t, name, out):
    if not t['over_time']:
        return
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    cols = {m: i + 3 for i, m in enumerate(METRICS)}
    series = {}
    for r in t['over_time']:
        series.setdefault((r[0], r[1]), []).append(r)
    for ax, m in zip(axes, ('regret', 'pairwise', 'agree', 'h16')):
        style(ax)
        for (v, origin), rs in series.items():
            rs = sorted(rs, key=lambda x: x[2])
            ax.plot([x[2] for x in rs], [x[cols[m]] for x in rs], color=FAMILY_COLOR[family(v)], lw=1.4,
                    ls='-' if origin == 'colab' else ':', marker='o' if origin == 'colab' else 's', ms=3)
        if t['released']:
            ax.axhline(t['released'][m], color=INK2, ls='--', lw=1.2)
        if m == 'h16':
            ax.set_yscale('log')
        ax.set_title(m + (' (lower better)' if m in LOWER else ' (higher better)'), fontsize=8, color=INK)
        ax.set_xlabel('training step', color=INK2, fontsize=8)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=FAMILY_COLOR[f], label=f) for f in FAMILY_COLOR] +
               [Line2D([], [], color=INK2, ls='-', label='Colab T4 log'), Line2D([], [], color=INK2, ls=':', label='local log'),
                Line2D([], [], color=INK2, ls='--', label='released (step 0)')],
               loc='lower center', ncol=9, fontsize=7, frameon=False)
    fig.suptitle(f'Selection-split metrics during training, {name}', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, .08, 1, .94))
    fig.savefig(out / 'figures' / f'{name}_selection_over_training.png', dpi=200)
    plt.close(fig)


def fig_curves(plt, t, name, out):
    by = {}
    for r in t['curves']:
        if r[3] is not None:
            by.setdefault(r[0], []).append(r)
    if not by:
        return
    n = len(by)
    cols = min(4, n)
    fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(3.2 * cols, 2.6 * math.ceil(n / cols)), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, (v, rs) in zip(axes.flat, sorted(by.items())):
        ax.axis('on')
        style(ax)
        rs = sorted(rs, key=lambda x: (x[1] != 'colab', x[2]))
        ax.plot([x[2] for x in rs], [x[3] for x in rs], color=FAMILY_COLOR[family(v)], lw=1.4, label='total loss')
        if any(x[5] is not None for x in rs):
            ax.plot([x[2] for x in rs if x[5] is not None], [x[4] for x in rs if x[5] is not None], color=INK2, lw=1.2, label='prediction part')
        ax.set_yscale('log')
        ax.set_title(v, fontsize=8, color=INK)
        ax.set_xlabel('step', fontsize=7, color=INK2)
    fig.suptitle(f'Training loss (mean over each 25-step logging window), {name}', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / 'figures' / f'{name}_training_curves.png', dpi=200)
    plt.close(fig)


def fig_ranking(plt, t, name, out):
    rank = {v: sorted([r for r in t['curves'] if r[0] == v and r[5] is not None], key=lambda x: x[2])
            for v in {r[0] for r in t['curves']}}
    rank = {v: rs for v, rs in rank.items() if rs}
    if not rank:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for v, rs in rank.items():
        c = FAMILY_COLOR['ranking']
        axes[0].plot([x[2] for x in rs], [x[5] for x in rs], lw=1.4, label=v)
        axes[1].plot([x[2] for x in rs], [x[4] if x[4] is not None else float('nan') for x in rs], lw=1.4, label=v)
        axes[2].plot([x[2] for x in rs], [x[6] for x in rs], lw=1.4, label=v)
    axes[0].axhline(math.log(15), color=INK2, ls='--', lw=1.2)
    axes[0].text(5, math.log(15) * 1.005, 'uniform guess over 15 candidates = ln 15', fontsize=7, color=INK2)
    for ax, title in zip(axes, ('ranking loss (ListNet / pairwise)', 'prediction loss part (latent MSE)', 'gradient norm before clipping (clip = 1)')):
        style(ax)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel('step', fontsize=8, color=INK2)
    axes[1].set_yscale('log')
    axes[2].set_yscale('log')
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f'Ranking objectives: loss, prediction damage and gradient size, {name}', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / 'figures' / f'{name}_ranking_diagnosis.png', dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path('runs/wm-local'))
    p.add_argument('--report', type=Path, default=None, help='fresh select-split metrics.json from `colab evaluate`')
    p.add_argument('--out', type=Path, default=None)
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.wm_experiments import colab
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.edgecolor': AXIS})
    root = a.root
    screen_steps = colab.read_config(root)['screen_steps']
    out = a.out or root / 'report' / colab.unique_name()
    if out.exists():
        raise SystemExit(f'{out} exists; reports are never overwritten')
    report = json.loads(a.report.read_text()) if a.report else None
    groups = ['equal-steps'] + sorted(p.name for p in root.glob('equal-compute-*') if p.is_dir())
    for group in groups:
        if not (root / group).exists():
            continue
        t = build_table(root, group, screen_steps, report if group == 'equal-steps' else None)
        name = 'screening_equal_steps' if group == 'equal-steps' else 'equal_compute_' + group.removeprefix('equal-compute-')
        write_tables(out, name, t)
        for fn in (fig_metrics, fig_per_step, fig_over_time, fig_curves, fig_ranking):
            fn(plt, t, name, out)
        done = [r['variant'] for r in t['rows'] if r['regret'] is not None]
        print(f'{group}: {len(done)} variants with metrics: {done}')
        missing = [r['variant'] for r in t['rows'] if r['regret'] is None]
        if missing:
            print(f'  no select-split metrics recoverable for: {missing}')
    print('Wrote', out)


if __name__ == '__main__':
    main()
