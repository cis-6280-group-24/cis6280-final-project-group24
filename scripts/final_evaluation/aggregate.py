"""Report-ready tables from the official evaluator's JSON reports (read-only).

    python -m scripts.final_evaluation.aggregate
    python -m scripts.final_evaluation.aggregate --root rtx5090=runs/final_evaluation --root gpu96=/path/to/copied/results

Each --root is one results tree written by launch.py on one machine (<root>/<config>/*.json plus
launches/*/launch.json and imports/*/import.json). Outputs go to <first root>/aggregate/ (or --out):
  results.csv, results.md      one row per (root, configuration)
  experiment_a_paired.md       scripts/compare_evals.py output with unsupported time ratios masked

Metric. Mean boxes is the evaluator's own summary['mean_max_placed'] for each sample seed: the mean
over episodes of max_placed, the peak over the episode of info['placed'] (stacked boxes in the
goal zone, StackTaskEnv.step). It is the README's "Mean boxes", not final count or success.
The official number averages the three per-seed values (= the mean over all 900 episodes).
Each per-seed value is cross-checked against its episode list. A configuration missing a seed is
INCOMPLETE; one failing a protocol or checkpoint check is INVALID or UNVERIFIED. None is scored.

Compute. ratio = mean agent_s per episode / mean agent_s of the OFFICIAL baseline planner
(official_planner) in the same root. It is valid only when every report of both configurations
was launched by launch.py on the same physical GPU(s) with the same worker count. Otherwise,
including imported reports, mixed sources, other GPUs or a missing or incomplete baseline, the ratio
is "unavailable", and no 3x verdict or points are given. Comparisons with any other
configuration (for example 2.7x relative to s4a goal16) say nothing about the 3x limit.

Points (Training Track) = round(clip(10 + 10 (mean boxes - 1.41), 0, 20)), halves rounded up,
only for official rows with a valid ratio <= 3.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from . import configs as C
from . import reports as R

REPO = Path(__file__).resolve().parents[2]
BASELINE = 'official_planner'


def round_half_up(x):
    return int(math.floor(x + 0.5))


def performance_points(mean_boxes):
    # round(..., 9) removes float noise such as 10 + 10 * (1.46 - 1.41) = 10.4999999 before rounding halves up.
    return round_half_up(round(min(20.0, max(0.0, 10 + 10 * (mean_boxes - C.PUBLISHED_PLANNER))), 9))


def source_key(src):
    if src is None:
        return None
    return (src['origin'], tuple(src['gpu_uuids']), tuple(src['gpu_names']), src['gpu_count'], src['workers'])


def describe_source(src):
    if src is None:
        return 'no launch or import record'
    gpus = '+'.join(src['gpu_names']) or 'unknown GPU'
    return f"{src['origin']}: {gpus} x{src['gpu_count']}, {src['workers']} workers" + (f", host {src['host']}" if src.get('host') else '')


def collect(cfg, cfg_dir, official_scenes, root_label):
    row = dict(root=root_label, configuration=cfg.name, label=cfg.label, kind=cfg.kind, planner=cfg.planner,
               noise_scale=cfg.noise_scale, candidates=cfg.candidates, problems=[], notes=[], sources=[])
    found = R.load_reports(cfg_dir)
    for bad in R.unreadable_json(cfg_dir):
        row['problems'].append(f'{bad.name}: unreadable JSON')
    timing = R.timing_sources(cfg_dir)
    by_seed = {}
    for path, rep in found:
        if rep['kind'] != cfg.kind or rep['config'] != cfg.agent:
            row['problems'].append(f'{path.name}: kind/config {rep["kind"]} {rep["config"]} does not match the registry')
            continue
        seed = rep['sample_seed']
        if seed in by_seed:
            row['problems'].append(f'duplicate reports for sample seed {seed}: {by_seed[seed][0].name}, {path.name}')
            continue
        for problem in R.protocol_problems(rep, official_scenes):
            row['problems'].append(f'{path.name}: {problem}')
        placed = [e['max_placed'] for e in rep['episodes']]
        if placed and abs(statistics.fmean(placed) - rep['summary']['mean_max_placed']) > 1e-9:
            row['problems'].append(f'{path.name}: summary mean_max_placed disagrees with its episodes')
        by_seed[seed] = (path, rep)

    # Checkpoint identity, from the hashes the launcher computed or the import asserted.
    unverified = False
    needed = [cfg.policy, 'world_model'] + (['goals'] if cfg.uses_goals else [])
    for seed, (path, _) in by_seed.items():
        src = timing.get(path.name)
        hashes = (src or {}).get('sha256') or {}
        for key in needed:
            got, want = hashes.get(key), C.ARTIFACTS[key][1]
            if got is None:
                unverified = True
                row['notes'].append(f'{path.name}: {key} SHA256 not recorded')
            elif got != want:
                row['problems'].append(f'{path.name}: {key} SHA256 {got[:12]}... is not the expected {want[:12]}...')

    seeds = sorted(by_seed)
    episodes = [e for s in seeds for e in by_seed[s][1]['episodes']]
    pairs = [(e['scene_seed'], s) for s in seeds for e in by_seed[s][1]['episodes']]
    if len(pairs) != len(set(pairs)):
        row['problems'].append('duplicated (scene seed, sample seed) pairs')
    missing = [s for s in C.OFFICIAL_SAMPLE_SEEDS if s not in by_seed]
    if row['problems']:
        status = 'INVALID'
    elif missing:
        status = 'INCOMPLETE'
    elif unverified:
        status = 'UNVERIFIED'
    else:
        status = 'official'
    reps = [by_seed[s][1] for s in seeds]
    row.update(status=status, missing_sample_seeds=missing, sample_seeds=seeds,
               scenes=len({e['scene_seed'] for e in episodes}), episodes=len(episodes),
               policy_checkpoint=sorted({r['policy'] for r in reps}),
               world_model_checkpoint=sorted({str(r['world_model']) for r in reps}),
               code=sorted({str(r['code']) for r in reps}),
               sources=[str(by_seed[s][0]) for s in seeds],
               per_seed={s: by_seed[s][1]['summary']['mean_max_placed'] for s in seeds})
    if any(str(c).endswith('-dirty') for c in row['code']):
        row['notes'].append('some reports were evaluated from a checkout with modified tracked files (-dirty)')
    if len(row['code']) > 1:
        row['notes'].append(f"reports come from different code commits: {', '.join(row['code'])}")

    # Timing provenance per report; agent_s is pooled only within one source.
    per_source = {}
    for s in seeds:
        path, rep = by_seed[s]
        src = timing.get(path.name)
        entry = per_source.setdefault(source_key(src), dict(source=src, seeds=[], agent_s=[]))
        entry['seeds'].append(s)
        entry['agent_s'] += [e['agent_s'] for e in rep['episodes']]
    row['timing_breakdown'] = [dict(source=describe_source(v['source']), seeds=v['seeds'],
                                    mean_agent_s=statistics.fmean(v['agent_s'])) for v in per_source.values()]
    single = len(per_source) == 1 and None not in per_source
    row['timing'] = next(iter(per_source.values()))['source'] if single else None
    row['timing_problem'] = None if single else (
        'no timing record' if None in per_source else
        'reports measured under different timing sources: ' + '; '.join(
            f"seeds {v['seeds']} {describe_source(v['source'])}" for v in per_source.values()))
    if episodes:
        row['mean_boxes'] = statistics.fmean(row['per_seed'].values()) if not missing else \
            statistics.fmean(e['max_placed'] for e in episodes)
        row['mean_agent_s'] = statistics.fmean(e['agent_s'] for e in episodes) if single else None
        row['reached_4'] = statistics.fmean(e['max_placed'] >= C.OFFICIAL_TARGET_COUNT for e in episodes)
        row['final_success'] = statistics.fmean(bool(e['success']) for e in episodes)
    return row


def add_compute(rows):
    """Compute ratio against the official baseline planner of the same root, or 'unavailable'."""
    bases = {r['root']: r for r in rows if r['configuration'] == BASELINE}
    for r in rows:
        r.update(compute_ratio=None, within_3x=None, performance_points=None)
        base = bases.get(r['root'])
        if r.get('mean_boxes') is None:
            r['compute_basis'] = 'unavailable: no results'
        elif base is None:
            r['compute_basis'] = f"unavailable: no {BASELINE} results in root '{r['root']}'"
        elif base['status'] != 'official':
            r['compute_basis'] = f"unavailable: {BASELINE} is {base['status']}"
        elif base['timing'] is None or base['timing']['origin'] != 'launch':
            r['compute_basis'] = f"unavailable: {BASELINE} timing not measured by this workflow ({base['timing_problem'] or 'imported'})"
        elif r['timing'] is None:
            r['compute_basis'] = f"unavailable: {r['timing_problem']}"
        elif not R.same_timing(r['timing'], base['timing']):
            r['compute_basis'] = (f"unavailable: measured as {describe_source(r['timing'])}, baseline as "
                                  f"{describe_source(base['timing'])}")
        else:
            r['compute_ratio'] = r['mean_agent_s'] / base['mean_agent_s']
            r['within_3x'] = r['compute_ratio'] <= C.COMPUTE_LIMIT
            r['compute_basis'] = f"valid: same GPU(s) and workers as {BASELINE} ({describe_source(base['timing'])})"
        if r['status'] != 'official':
            r['points_note'] = f"{r['status']}: not scored"
        elif r['compute_ratio'] is None:
            r['points_note'] = 'not scored: compute ratio unavailable'
        elif not r['within_3x']:
            r['points_note'] = 'INELIGIBLE: exceeds the 3x compute limit'
        else:
            r['performance_points'] = performance_points(r['mean_boxes'])
            r['points_note'] = ''


def fmt(x, spec='.3f'):
    return '' if x is None else format(x, spec)


COLUMNS = ['root', 'label', 'configuration', 'status', 'policy_checkpoint', 'world_model_checkpoint', 'planner',
           'noise_scale', 'candidates', 'scenes', 'sample_seeds', 'episodes', 'mean_boxes', 'mean_boxes_seed0',
           'mean_boxes_seed2', 'mean_boxes_seed3', 'mean_agent_s', 'compute_ratio', 'compute_basis', 'within_3x',
           'performance_points', 'points_note', 'delta_vs_1.27', 'rel_vs_1.27', 'delta_vs_1.41', 'rel_vs_1.41',
           'reached_4', 'final_success', 'timing_sources', 'missing_sample_seeds', 'problems', 'notes', 'source_json']


def flat(r):
    mb = r.get('mean_boxes')
    return {
        'root': r['root'], 'label': r['label'], 'configuration': r['configuration'], 'status': r['status'],
        'policy_checkpoint': ';'.join(r['policy_checkpoint']), 'world_model_checkpoint': ';'.join(r['world_model_checkpoint']),
        'planner': r['planner'], 'noise_scale': r['noise_scale'], 'candidates': r['candidates'], 'scenes': r['scenes'],
        'sample_seeds': ' '.join(map(str, r['sample_seeds'])), 'episodes': r['episodes'],
        'mean_boxes': fmt(mb), **{f'mean_boxes_seed{s}': fmt(r['per_seed'].get(s)) for s in C.OFFICIAL_SAMPLE_SEEDS},
        'mean_agent_s': fmt(r.get('mean_agent_s'), '.1f') or 'unavailable (mixed or unknown timing)',
        'compute_ratio': fmt(r.get('compute_ratio'), '.2f') or 'unavailable',
        'compute_basis': r.get('compute_basis', ''),
        'within_3x': 'unavailable' if r.get('within_3x') is None else ('yes' if r['within_3x'] else 'NO'),
        'performance_points': '' if r.get('performance_points') is None else r['performance_points'],
        'points_note': r.get('points_note', ''),
        'delta_vs_1.27': fmt(None if mb is None else mb - C.PUBLISHED_POLICY, '+.3f'),
        'rel_vs_1.27': fmt(None if mb is None else (mb - C.PUBLISHED_POLICY) / C.PUBLISHED_POLICY, '+.1%'),
        'delta_vs_1.41': fmt(None if mb is None else mb - C.PUBLISHED_PLANNER, '+.3f'),
        'rel_vs_1.41': fmt(None if mb is None else (mb - C.PUBLISHED_PLANNER) / C.PUBLISHED_PLANNER, '+.1%'),
        'reached_4': fmt(r.get('reached_4'), '.1%'), 'final_success': fmt(r.get('final_success'), '.1%'),
        'timing_sources': ' | '.join(f"seeds {t['seeds']}: {t['source']} (agent_s {t['mean_agent_s']:.1f})"
                                     for t in r['timing_breakdown']),
        'missing_sample_seeds': ' '.join(map(str, r['missing_sample_seeds'])),
        'problems': ' | '.join(r['problems']), 'notes': ' | '.join(r['notes']),
        'source_json': ';'.join(r['sources']),
    }


def markdown(rows):
    lines = ['# Final evaluation results', '',
             f'Official protocol: {C.OFFICIAL_SCENES} validation scenes x sample seeds '
             f'{", ".join(map(str, C.OFFICIAL_SAMPLE_SEEDS))}, horizon {C.OFFICIAL_HORIZON}, target {C.OFFICIAL_TARGET_COUNT}. '
             'Mean boxes = evaluator summary.mean_max_placed (mean peak stacked boxes) averaged over sample seeds. '
             f'Compute ratio = mean agent_s / that of {BASELINE} on the same GPU(s) and workers; otherwise unavailable. '
             f'Points = round(clip(10 + 10 (mean boxes - {C.PUBLISHED_PLANNER}), 0, 20)).', '',
             '| Root | | Configuration | Status | Planner | Noise | Cand. | Episodes | Mean boxes | Seed 0 | Seed 2 | Seed 3 '
             '| agent_s/ep | Compute ratio | <= 3x | Points | vs 1.27 | vs 1.41 |',
             '|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    for r in rows:
        f = flat(r)
        status = f['status'] if f['status'] == 'official' else f'**{f["status"]}**'
        agent = f['mean_agent_s'] if r.get('mean_agent_s') is not None else 'unavailable'
        lines.append(f"| {f['root']} | {f['label']} | {f['configuration']} | {status} | {f['planner']} | {f['noise_scale']} | "
                     f"{f['candidates']} | {f['episodes']} | **{f['mean_boxes']}** | {f['mean_boxes_seed0']} | "
                     f"{f['mean_boxes_seed2']} | {f['mean_boxes_seed3']} | {agent} | {f['compute_ratio']} | "
                     f"{f['within_3x']} | {f['performance_points']} | {f['delta_vs_1.27']} ({f['rel_vs_1.27']}) | "
                     f"{f['delta_vs_1.41']} ({f['rel_vs_1.41']}) |")
    lines += ['', '## Provenance and checks', '']
    for r in rows:
        f = flat(r)
        lines += [f"### [{f['root']}] {f['label']} {f['configuration']} ({f['status']})",
                  f"- policy: `{f['policy_checkpoint']}`; world model: `{f['world_model_checkpoint']}`; code: {', '.join(r['code'])}",
                  f"- compute: {f['compute_basis']}",
                  f"- timing sources: {f['timing_sources'] or 'none'}",
                  f"- reached 4: {f['reached_4']}; final success: {f['final_success']}",
                  f"- points: {'n/a' if f['performance_points'] == '' else f['performance_points']} {f['points_note']}"]
        if r['missing_sample_seeds']:
            lines.append(f"- **missing sample seeds: {f['missing_sample_seeds']}**")
        lines += [f'- **problem:** {p}' for p in r['problems']] + [f'- note: {n}' for n in r['notes']]
        lines += [f'- source: `{s}`' for s in r['sources']] + ['']
    return '\n'.join(lines)


PAIRED = [
    ('Experiment A: world-model ranking on the s4a policy (reference: B, no ranking)',
     ['s4a_policy', 's4a_goal16', 's4a_elite32', 's4a_sequential16', 's4a_noise_mppi']),
    ('Planner modification vs the original planner, both on the s4a policy (reference: C)',
     ['s4a_goal16', 's4a_elite32', 's4a_sequential16', 's4a_noise_mppi']),
    ('Official checkpoints: planner vs policy (reference: official policy)', ['official_policy', BASELINE]),
]


def pick(rows, name, allow_incomplete):
    """The row used for paired comparisons: the first official one (root order)."""
    ok = ('official', 'INCOMPLETE') if allow_incomplete else ('official',)
    for r in rows:
        if r['configuration'] == name and r['sources'] and r['status'] in ok:
            return r
    return None


def mask_time_ratios(text, chosen, ref):
    """Replace compare_evals time ratios and per-episode planning seconds that are not valid."""
    out, section = [], None
    for line in text.splitlines():
        if line.startswith('| Method |'):
            section = 'table'
        elif line.startswith('| Method vs'):
            section = 'ratios'
        elif not line.startswith('|'):
            section = None
        cells = line.split(' | ')
        if section and line.startswith('| ') and not line.startswith('|---') and len(cells) > 2:
            name = cells[0][2:].strip()
            row = chosen.get(name)
            if section == 'table' and row is not None and row.get('mean_agent_s') is None:
                cells[-1] = 'mixed/unknown timing |'
            if section == 'ratios' and row is not None and not (
                    row['timing'] and ref['timing'] and R.same_timing(row['timing'], ref['timing'])):
                cells[-1] = 'unavailable (different timing source) |'
            line = ' | '.join(cells)
        out.append(line)
    return '\n'.join(out)


def paired(rows, allow_incomplete):
    out = ['# Paired comparisons (scripts/compare_evals.py)', '',
           'Episodes are paired on (scene seed, sample seed); 95% paired bootstrap CI over episodes. Outcome '
           'differences are valid across machines; time ratios are shown only for configurations measured on the '
           'same GPU(s) with the same workers, and are relative to the reference shown, not the official baseline '
           'planner, so they say nothing about the 3x limit (see results.md).', '']
    for title, names in PAIRED:
        chosen = {n: pick(rows, n, allow_incomplete) for n in names}
        usable = [n for n in names if chosen[n] is not None]
        if len(usable) < 2 or usable[0] != names[0]:
            out += [f'## {title}', '', f'Skipped: needs {names[0]} and at least one other complete configuration '
                    f'(available: {usable or "none"}).', '']
            continue
        cmd = [sys.executable, str(REPO / 'scripts/compare_evals.py'),
               *(f"{n}={','.join(chosen[n]['sources'])}" for n in usable)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        body = mask_time_ratios(res.stdout.strip(), chosen, chosen[names[0]]) if res.returncode == 0 else res.stderr.strip()
        out += [f'## {title}', '']
        if any(chosen[n]['status'] != 'official' for n in usable):
            out += ['**Includes INCOMPLETE configurations: not an official comparison.**', '']
        roots = {chosen[n]['root'] for n in usable}
        if len(roots) > 1:
            out += [f'Rows come from different machines ({", ".join(sorted(roots))}).', '']
        out += ['```', ' '.join(cmd[1:]), '```', '', body, '']
    return '\n'.join(out)


def parse_root(spec):
    label, sep, path = spec.partition('=')
    if not sep:
        path = spec
        label = Path(spec).resolve().parent.name if Path(spec).name == 'final_evaluation' else Path(spec).name
    return label, Path(path).expanduser().resolve()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', action='append', default=None,
                   help='[LABEL=]PATH of a results tree; repeat for several machines '
                        '(default: <main checkout>/runs/final_evaluation)')
    p.add_argument('--out', default=None, help='default: <first root>/aggregate')
    p.add_argument('--allow-incomplete-comparisons', action='store_true',
                   help='also run paired comparisons on INCOMPLETE configurations (labelled as such)')
    args = p.parse_args()
    if not args.root:
        from .launch import default_data_root
        args.root = [f"local={default_data_root() / 'runs/final_evaluation'}"]
    roots = [parse_root(s) for s in args.root]
    if len({label for label, _ in roots}) != len(roots):
        raise SystemExit('root labels must be unique; use LABEL=PATH')
    official_scenes = R.official_scene_seeds(REPO)
    rows = []
    for label, root in roots:
        if not root.is_dir():
            raise SystemExit(f'{root} does not exist')
        rows += [collect(c, root / c.name, official_scenes, label) for c in C.CONFIGS if (root / c.name).is_dir()]
    rows = [r for r in rows if r['sources'] or r['problems']]
    if not rows:
        raise SystemExit('no evaluator reports under the given roots')
    add_compute(rows)
    out = Path(args.out or roots[0][1] / 'aggregate')
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(flat(r) for r in rows)
    (out / 'results.md').write_text(markdown(rows) + '\n')
    (out / 'experiment_a_paired.md').write_text(paired(rows, args.allow_incomplete_comparisons) + '\n')
    for r in rows:
        f = flat(r)
        print(f"[{f['root']}] {f['label']:3} {f['configuration']:18} {f['status']:10} boxes {f['mean_boxes'] or '-':>6} "
              f"ratio {f['compute_ratio']:>11} points {f['performance_points'] if f['performance_points'] != '' else '-'}")
    print(f'wrote {out}/results.csv, results.md, experiment_a_paired.md')


if __name__ == '__main__':
    main()
