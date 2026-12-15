"""Regenerate results/figures/*.png from existing result tables. Runs no simulation or training.

    python results/analysis/make_figures.py
Inputs: results/analysis/official_metrics.csv, paired_comparisons.csv, results/experiment_manifest.csv
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results' / 'figures'
OUT.mkdir(exist_ok=True)
rd = lambda p: list(csv.DictReader(open(ROOT / p)))
off = {r['method']: r for r in rd('results/analysis/official_metrics.csv')}
pair = rd('results/analysis/paired_comparisons.csv')
man = {r['experiment_id']: r for r in rd('results/experiment_manifest.csv')}
LABEL = {'official_planner_A': 'A: official\nplanner', 's4a_policy_only': 'S4a policy\nonly',
         'sequential_released': 'Sequential +\nreleased WM\n(selected)', 'sequential_teacher': 'Sequential +\nteacher WM'}
COL = {'official_planner_A': '#888888', 's4a_policy_only': '#4c78a8', 'sequential_released': '#e45756', 'sequential_teacher': '#f58518'}
order = list(LABEL)
NOTE = 'OFFICIAL: 300 val scenes x sample seeds 0,2,3 = 900 episodes per configuration'

# 1. official comparison
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, key, title in zip(ax, ('mean_peak_boxes', 'success', 'final_stable_stack'),
                         ('Mean peak boxes', 'Success rate (all 4 stacked at end)', 'Mean final stable stack count')):
    v = [float(off[m][key]) for m in order]
    a.bar(range(4), v, color=[COL[m] for m in order])
    a.set_xticks(range(4)); a.set_xticklabels([LABEL[m] for m in order], fontsize=7)
    a.set_title(title, fontsize=10)
    for i, x in enumerate(v):
        a.text(i, x, f'{x:.1%}' if key == 'success' else f'{x:.2f}', ha='center', va='bottom', fontsize=8)
fig.suptitle(NOTE, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'official_comparison.png', dpi=150); plt.close(fig)

# 2. compute vs score
fig, a = plt.subplots(figsize=(6, 4.2))
for m in order:
    a.scatter(float(off[m]['compute_ratio']), float(off[m]['mean_peak_boxes']), s=70, color=COL[m], label=LABEL[m].replace('\n', ' '))
a.axvline(3.0, ls='--', color='k', lw=0.8); a.text(3.0, 1.2, ' 3x compute limit', fontsize=8)
a.set_xlim(0, 3.4); a.set_xlabel('Mean agent seconds / episode, relative to reference planner A')
a.set_ylabel('Mean peak boxes'); a.legend(fontsize=7, loc='lower right'); a.set_title('Compute vs score (official, 900 episodes)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT / 'compute_vs_score.png', dpi=150); plt.close(fig)

# 3. paired deltas (95% scene-cluster bootstrap CIs)
want = [('s4a_policy_only', 'official_planner_A'), ('sequential_released', 'official_planner_A'), ('sequential_teacher', 'official_planner_A'),
        ('sequential_released', 's4a_policy_only'), ('sequential_teacher', 's4a_policy_only'), ('sequential_released', 'sequential_teacher')]
rows = [next(r for r in pair if r['method'] == m and r['reference'] == ref) for m, ref in want]
fig, a = plt.subplots(figsize=(8, 3.8))
for i, r in enumerate(rows):
    d, lo, hi = float(r['delta']), float(r['lo']), float(r['hi'])
    a.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt='o', color='#e45756' if lo > 0 or hi < 0 else '#888888', capsize=3)
a.axvline(0, color='k', lw=0.8); a.set_yticks(range(len(rows)))
a.set_yticklabels([f'{r["method"]} - {r["reference"]}' for r in rows], fontsize=8); a.invert_yaxis()
a.set_xlabel('Paired difference in mean peak boxes (95% CI, resampling scenes)')
a.set_title('Official paired comparisons (grey = interval includes 0)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT / 'official_paired_deltas.png', dpi=150); plt.close(fig)

# 4. planner screen (PRELIMINARY: 32 scenes, seed 0, s4a policy)
names = {'EXP-0005': 'action_mppi', 'EXP-0006': 'elite32', 'EXP-0007': 'goal16', 'EXP-0008': 'goal32', 'EXP-0009': 'noise_mppi',
         'EXP-0010': 'policy_only', 'EXP-0011': 'sequential16'}
fig, a = plt.subplots(figsize=(6.5, 4.2))
for k, n in names.items():
    r = man[k]
    a.scatter(float(r['mean_agent_seconds']), float(r['mean_peak_boxes']), s=60)
    a.annotate(n, (float(r['mean_agent_seconds']), float(r['mean_peak_boxes'])), fontsize=8, xytext=(4, 3), textcoords='offset points')
a.set_xlabel('Mean agent seconds / episode'); a.set_ylabel('Mean peak boxes')
a.set_title('PRELIMINARY planner screen: S4a policy, 32 scenes, seed 0\n(not official; wide uncertainty)', fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'preliminary_planner_screen32.png', dpi=150); plt.close(fig)

# 5. world-model strategies, 64-scene development runs (PRELIMINARY)
wm = {}
for k in (f'EXP-{i:04d}' for i in range(20, 28)):
    r = man[k]; wm[(r['experiment_name'].split(' / ')[0], r['experiment_name'].split(' / ')[1])] = float(r['mean_peak_boxes'])
variants = ['released', 'self', 'teacher', 'scheduled-const50']
fig, a = plt.subplots(figsize=(7, 4))
w = 0.38
for j, kind in enumerate(('goal', 'sequential')):
    a.bar([i + (j - .5) * w for i in range(len(variants))], [wm.get((v, kind), 0) for v in variants], w, label=kind)
a.set_xticks(range(len(variants))); a.set_xticklabels(variants, fontsize=8); a.set_ylim(1.5, 3)
a.set_ylabel('Mean peak boxes'); a.legend()
a.set_title('PRELIMINARY world-model strategies: 64 scenes, seed 0, S4a policy\n(development run; not official)', fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'preliminary_wm_strategies_dev64.png', dpi=150); plt.close(fig)
print('wrote', sorted(p.name for p in OUT.glob('*.png')))
