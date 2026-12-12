"""Small closed-loop DEVELOPMENT evaluations of fine-tuned world models (never the official 900-episode run).

Nothing here launches an evaluation: `commands` prints them, `verify` and `analyze` only read finished reports.

  commands --candidate WM.pt --name NAME [--start-seed 100000 --scenes 64 --planners]
        s4a policy (noise_scale 0.5) + the ORIGINAL GoalPlanningAgent (candidates 16, generate 16, execute 1,
        tau 0.25) with the candidate world model; only --world-model differs from configuration C. Reports go to
        runs/dev_eval/<name>, never to runs/final_evaluation. --planners adds the optional planner variants
        (best-of-32, elite, noise-MPPI, sequential) with the SAME world model and policy.
  verify  --report C_dev.json --a A_s0.json [--b B_s0.json]
        checks the development report: 64 scenes = the first 64 official validation scenes, sample seed 0, same
        policy / planner settings as C, and that every episode also exists in the official A and B reports.
  analyze NAME=report.json ... --reference C --a A.json,... --b B.json,... --c C_dev.json
        per-method metrics and paired comparisons (mean peak-box improvement with a paired 95% bootstrap CI,
        win/tie/loss, success difference) against C (isolates the world-model change), B (benefit of WM ranking)
        and A (matched compute ratio), restricted to the episodes the methods share.

The development scenes (the first 64) are used to pick a world model; confirm on scenes that were not used for
that choice with `--start-seed 100064` (scenes 100064-100127), also covered by the official A and B reports.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

S4A_POLICY = 'assignment/training/shared_data/step-010000.pt'
S4A_POLICY_SHA = '97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338'
RELEASED = 'checkpoints/jepa/smwm-c3/model.pt'
GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'
# Copied verbatim from scripts/final_evaluation/configs.py (sarah/final-evaluation): s4a_goal16 (C) and the optional
# planners D (elite), D2 (sequential), D3 (noise MPPI). Best-of-32 is not a registered configuration there.
C_KW = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "noise_scale": 0.5}
PLANNERS = {
    'best_of_32': ('goal', dict(C_KW, candidates=32)),
    'elite32': ('elite', dict(C_KW, elites=4, per_elite=4, sigma=0.3, control_extra=0)),
    'sequential16': ('sequential', C_KW),
    'noise_mppi': ('mppi_noise', dict(C_KW, samples=16, iters=1, sigma=0.5, sigma_decay=0.5, lam=0.1, select='min')),
}


def evaluator(kind, wm, cfg, out_dir, a):
    root = Path(a.data_root).expanduser()
    wm = str(Path(wm).resolve()) if Path(wm).exists() else str(root / wm)
    out_dir = root / out_dir
    cmd = [a.python, '-m', 'assignment.training.planning.evaluate', str(root / S4A_POLICY), '--world-model', wm,
           '--kind', kind]
    if kind != 'df':
        cmd += ['--goals', str(root / GOALS)]
    cmd += ['--scenes', str(a.scenes), '--sample-seeds', '0', '--target-count', '4', '--horizon', '1795']
    if a.start_seed != 100000:
        cmd += ['--start-seed', str(a.start_seed)]
    cmd += ['--configs', f"'{json.dumps(cfg, separators=(',', ':'))}'", '--gpus', a.gpus, '--workers', str(a.workers),
            '--out-dir', str(out_dir)]
    return ' '.join(cmd)


def cmd_commands(a):
    from scripts.wm_experiments.closed_loop import check
    info = check(a.candidate, RELEASED)
    if not info['ok']:
        raise SystemExit(f'candidate fails the frozen-encoder/compatibility check: {info["problems"]}')
    root = Path(a.out_root)
    tag = f'{a.name}-n{a.scenes}-s{a.start_seed}'
    print(f'# {a.name}: sha256 {info["candidate_sha256"][:16]}...  loader: {info["loader"]}')
    print(f'# {info["planner_note"]}')
    if info['full_diffusion']:
        print('# WARNING: full diffusion multiplies world-model cost in the planner; measure agent_s against A '
              'before spending more than this development run (3x rule).')
    print('# Same GPU, same --workers as the official A/B/C runs, and NO other GPU job during the run: agent_s is\n'
          '# timed per episode and is compared with A.\n')
    print('# C-dev: s4a + original planner + this world model')
    print(evaluator('goal', a.candidate, C_KW, root / tag, a))
    if a.control:
        print('\n# C-dev control: same scenes with the RELEASED world model (only if no c64 report exists)')
        print(evaluator('goal', RELEASED, C_KW, root / f'c-released-n{a.scenes}-s{a.start_seed}', a))
    if a.planners:
        print('\n# Optional planner variants, same policy and world model (control = the C-dev command above)')
        for key, (kind, cfg) in PLANNERS.items():
            print(f'# {key}')
            print(evaluator(kind, a.candidate, cfg, root / f'{tag}-{key}', a))


def load(path):
    return json.loads(Path(path).read_text())


def episodes(paths):
    eps, metas = {}, []
    for path in str(paths).split(','):
        r = load(path)
        metas.append(r)
        for e in r['episodes']:
            eps[(e['scene_seed'], r.get('sample_seed', 0))] = e
    return eps, metas


def sha256(path):
    from assignment.training.training.durable_checkpoint import sha256 as f
    return f(path)


def cmd_verify(a):
    c, (cm,) = episodes(a.report)[0], episodes(a.report)[1]
    problems = []
    seeds = sorted(k[0] for k in c)
    sample = {k[1] for k in c}
    print(f'episodes {len(c)}, sample seeds {sorted(sample)}, scene seeds {seeds[0]}..{seeds[-1]}')
    if sample != {0}:
        problems.append('development report must be sample seed 0')
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        problems.append('scene seeds are not consecutive')
    if cm['config'] != C_KW:
        problems.append(f'planner settings differ from C: {cm["config"]}')
    if cm['kind'] != 'goal':
        problems.append(f'kind {cm["kind"]}')
    task = cm.get('task', {})
    if task.get('target_count') != 4 or task.get('horizon') != 1795:
        problems.append(f'task differs from the official one: {task}')
    if Path(cm['policy']).resolve() != Path(S4A_POLICY).resolve() and sha256(cm['policy']) != S4A_POLICY_SHA:
        problems.append('policy is not the s4a checkpoint')
    print('world model:', cm['world_model'], '| policy:', cm['policy'], '| wall_s', cm.get('wall_s'))
    for label, paths in (('A', a.a), ('B', a.b)):
        if paths:
            ref, metas = episodes(paths)
            missing = [k for k in c if k not in ref]
            print(f'{label}: {len(ref)} official episodes; development episodes missing from it: {len(missing)}')
            if missing:
                problems.append(f'{label} lacks {len(missing)} of the development episodes (scene/seed mismatch)')
            if len(metas) and metas[0]['task'] != task:
                problems.append(f'{label} task differs')
    print('OK: development report is consistent' if not problems else 'PROBLEMS:\n  ' + '\n  '.join(problems))
    sys.exit(bool(problems))


def metrics(eps):
    placed = np.array([e['max_placed'] for e in eps], float)
    out = dict(episodes=len(eps), mean_peak_boxes=placed.mean(), full_stack_success=np.mean([e['success'] for e in eps]),
               final_stable_stack_mean=np.mean([e['final_count'] for e in eps]),
               ground_fall_episode_freq=np.mean([e['ground_falls'] > 0 for e in eps]),
               mean_agent_s=np.mean([e['agent_s'] for e in eps]))
    for k in range(1, 5):
        out[f'reach_ge{k}'] = np.mean(placed >= k)
    for k in range(5):
        out[f'final_stack_eq{k}'] = np.mean([e['final_count'] == k for e in eps])
    return out


def paired(x, y, resamples=10000, seed=0):
    """y - x per episode: mean, paired bootstrap 95% CI, win/tie/loss (y wins)."""
    d = np.asarray(y, float) - np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (resamples, len(d)))].mean(1)
    return dict(mean=d.mean(), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                win=int((d > 0).sum()), tie=int((d == 0).sum()), loss=int((d < 0).sum()), n=len(d))


def cmd_analyze(a):
    named = {}
    for spec in a.methods:
        name, _, path = spec.partition('=')
        named[name] = episodes(path)[0]
    refs = {k: episodes(v)[0] for k, v in (('A', a.a), ('B', a.b), ('C', a.c)) if v}
    allm = {**refs, **named}
    common = set.intersection(*(set(e) for e in allm.values()))
    keys = sorted(common)
    print(f'paired episodes shared by every method: {len(keys)} '
          f'({len({k[0] for k in keys})} scenes x {len({k[1] for k in keys})} sample seeds); '
          f'dropped: { {n: len(e) - len(keys) for n, e in allm.items() if len(e) != len(keys)} }')
    if not keys:
        raise SystemExit('no shared episodes')
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; analyses are never overwritten')
    out.mkdir(parents=True)
    table = {n: metrics([e[k] for k in keys]) for n, e in allm.items()}
    a_agent = table['A']['mean_agent_s'] if 'A' in table else None
    a_full = np.mean([e['agent_s'] for e in episodes(a.a)[0].values()]) if a.a else None
    for n, m in table.items():
        m['compute_ratio_vs_A_matched'] = m['mean_agent_s'] / a_agent if a_agent else None
        m['compute_ratio_vs_A_all_episodes'] = m['mean_agent_s'] / a_full if a_full else None
    comps = []
    for n in named:
        for r in ('C', 'B', 'A'):
            if r in refs and r != n:
                p = paired([refs[r][k]['max_placed'] for k in keys], [named[n][k]['max_placed'] for k in keys])
                s = paired([refs[r][k]['success'] for k in keys], [named[n][k]['success'] for k in keys])
                comps.append(dict(method=n, versus=r, **{f'peak_{k}': v for k, v in p.items()},
                                  success_diff=s['mean'], success_lo=s['lo'], success_hi=s['hi']))
    cols = sorted({k for m in table.values() for k in m})
    with (out / 'metrics.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', *cols])
        for n, m in table.items():
            w.writerow([n, *[m.get(c) for c in cols]])
    with (out / 'paired.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(comps[0]) if comps else ['none'])
        w.writeheader()
        w.writerows(comps)
    (out / 'analysis.json').write_text(json.dumps(dict(metrics=table, paired=comps, episodes=len(keys)), indent=1, default=float))
    print(f'\n{"method":14} peak  success  >=1   >=2   >=3   >=4   final  ground  agent_s  ratio(A matched)')
    for n, m in table.items():
        print(f'{n:14} {m["mean_peak_boxes"]:.3f} {m["full_stack_success"]:.3f}   ' +
              ' '.join(f'{m[f"reach_ge{k}"]:.2f}' for k in range(1, 5)) +
              f'  {m["final_stable_stack_mean"]:.2f}  {m["ground_fall_episode_freq"]:.3f}   {m["mean_agent_s"]:.1f}   '
              + (f'{m["compute_ratio_vs_A_matched"]:.2f}' if m['compute_ratio_vs_A_matched'] else '-'))
    print('\nPaired change in peak boxes (method - versus), 95% paired bootstrap CI, win/tie/loss for the method:')
    for c in comps:
        print(f'  {c["method"]} vs {c["versus"]}: {c["peak_mean"]:+.3f} [{c["peak_lo"]:+.3f}, {c["peak_hi"]:+.3f}]  '
              f'{c["peak_win"]}/{c["peak_tie"]}/{c["peak_loss"]}  success {c["success_diff"]:+.3f}')
    print('Wrote', out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('commands')
    q.add_argument('--candidate', type=Path, required=True)
    q.add_argument('--name', required=True)
    q.add_argument('--scenes', type=int, default=64)
    q.add_argument('--start-seed', type=int, default=100000)
    q.add_argument('--gpus', default='0')
    q.add_argument('--workers', type=int, default=10, help='must equal the official A/B/C worker count')
    q.add_argument('--out-root', default='runs/dev_eval', help='relative to --data-root')
    q.add_argument('--data-root', default='~/projects/cis6280-final-project',
                   help='main checkout holding the policy, released model, goals and runs/ (absolute paths are printed)')
    q.add_argument('--python', default='~/projects/cis6280-final-project/.venv/bin/python')
    q.add_argument('--control', action='store_true')
    q.add_argument('--planners', action='store_true')
    q.set_defaults(fn=cmd_commands)
    q = sub.add_parser('verify')
    q.add_argument('--report', required=True)
    q.add_argument('--a', help='official A report(s), comma separated')
    q.add_argument('--b', help='official B report(s), comma separated')
    q.set_defaults(fn=cmd_verify)
    q = sub.add_parser('analyze')
    q.add_argument('methods', nargs='+', help='NAME=report.json for each method under test (e.g. teacher=...)')
    q.add_argument('--a'), q.add_argument('--b'), q.add_argument('--c', help='C development report (released WM)')
    q.add_argument('--out', required=True)
    q.set_defaults(fn=cmd_analyze)
    a = p.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()
