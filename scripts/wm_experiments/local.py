"""Local (RTX 5090) continuation of the Colab world-model study. Every action is an explicit command; nothing
is chained to a next batch, and nothing runs in the background (concurrent variants are foreground children
of one command that waits for all of them).

  status  --root R                       recovery class of every variant + committed training state
  run     --root R --batch-id {0,3,4}    screen a batch to 1,000 steps (0 = repeat the two lost screens)
  run     --root R --variants A B ...    screen individual variants
          [--jobs N] [--data-device gpu|cpu|mmap] [--bench bench.json] [--force-jobs]
  select  --root R --report METRICS.json choose extension candidates from a FRESH select-split report
  extend  --root R --selection S.json    extend the selected variants (+ self control) to 5,000 steps
  extend  --root R --variants A B        extend explicit variants;  --variants all = every variant with state

Batches 1-2 were completed on Colab and are never repeated. Batch 0 repeats only what the download lost.
Skipping completed variants, resuming interrupted ones and the 5,000-step schedule are handled by
scripts.wm_experiments.colab.run_variants (unchanged logic); this module only schedules those calls.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from scripts.wm_experiments import colab
from scripts.wm_experiments.suites import VARIANTS

RECOVERY_BATCH = ['self', 'self-rank']        # lost from the Drive download (see recovery/RECOVERY.json)
BATCHES = {'0': RECOVERY_BATCH, **{k: v for k, v in colab.BATCHES.items() if k in ('3', '4')}}
PLANNER_ROLLOUT_COST = {'diffusion-full': 10}  # predictor calls per rollout step in the planner (df_sample_steps)
DEFAULT_ACTIVATION_GIB = 6.0                   # ESTIMATE per training process until a benchmark measures it


def torch_total_gib():
    import torch
    return torch.cuda.get_device_properties(0).total_memory / 2**30


def guard_concurrency(root, jobs, data_device, bench=None, force=False):
    """Refuse GPU-resident data x N processes that would not fit, using measured numbers when available."""
    if jobs <= 1 or data_device != 'gpu':
        return
    config = colab.read_config(root)
    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()):
        inv = colab.inventory(config)
    data = inv['train']['uncompressed_gib']
    per = DEFAULT_ACTIVATION_GIB
    basis = 'ESTIMATE'
    if bench:
        points = json.loads(Path(bench).read_text())['points']
        peaks = [p['peak_reserved_gib'] for k, p in points.items() if 'peak_reserved_gib' in p and k.endswith(f'@{config["batch"]}')]
        if peaks:
            per, basis = max(peaks), 'measured peak (benchmark)'
    need = jobs * (data + per)
    have = 0.9 * torch_total_gib()
    msg = f'{jobs} jobs x ({data:.1f} GiB data + {per:.1f} GiB activations, {basis}) = {need:.1f} GiB vs {have:.1f} GiB usable'
    print(msg)
    if need > have and not force:
        raise SystemExit(f'{msg}: does not fit with --data-device gpu. Use --data-device mmap (shared page cache) '
                         'or fewer --jobs; --force-jobs overrides.')


def child(root, variants, phase, data_device, log_dir):
    cmd = [sys.executable, '-m', 'scripts.wm_experiments.colab', 'run', '--root', str(root), '--phase', phase,
           '--variants', *variants]
    if data_device:
        cmd += ['--data-device', data_device]
    log = Path(log_dir) / f'{colab.unique_name()}-{phase}-{"+".join(variants)}.log'
    with log.open('x') as out:
        print('start', ' '.join(cmd[3:]), '->', log, flush=True)
        code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT).returncode
    print('done ' if code == 0 else f'FAILED (exit {code}) ', '+'.join(variants), '| log:', log, flush=True)
    return code


def schedule(root, names, phase, jobs, data_device, bench=None, force=False):
    root = Path(root)
    log_dir = root / 'local-logs'
    log_dir.mkdir(exist_ok=True)
    colab.read_config(root)
    guard_concurrency(root, jobs, data_device, bench, force)
    if jobs <= 1:
        colab.run_variants(root, names, phase, 'steps', None, data_device)
        return 0
    first = []
    if phase == 'extend':   # run_variants always pulls the self control into an extension; do it once, alone
        first = ['self']
        names = [n for n in names if n != 'self']
        if child(root, first, phase, data_device, log_dir):
            raise SystemExit('self control did not finish; not starting the others')
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(lambda n: child(root, [n], phase, data_device, log_dir), names))
    colab.status(root)
    print(f'{sum(c == 0 for c in codes)}/{len(codes)} variants finished. Assigned variants only; no other batch was started.')
    return int(any(codes))


def valid_state_step(vdir):
    """Newest committed recovery generation (receipt + matching hash), without loading tensors."""
    best = None
    for receipt in (vdir / 'resume').glob('step-*.json') if (vdir / 'resume').exists() else []:
        try:
            r = json.loads(receipt.read_text())
            pt = receipt.parent / r['file']
            if pt.is_file() and pt.stat().st_size > 0:
                best = max(best or 0, r['step'])
        except (OSError, ValueError, KeyError):
            pass
    return best


def cmd_status(a):
    root = Path(a.root)
    for d in sorted((root / 'equal-steps').iterdir()):
        prov = d / 'provenance.json'
        info = json.loads(prov.read_text()) if prov.exists() else {}
        print(f'{d.name:24} screen.pt={"yes" if (d / "screen.pt").exists() else "no ":3} final.pt={"yes" if (d / "final.pt").exists() else "no ":3} '
              f'state_step={valid_state_step(d)} imported_status={info.get("status", "-")} hw={info.get("hardware", "-")}')
    print()
    colab.status(root)


def cmd_verify_data(a):
    """The local shard set must be exactly what Colab trained and selected on (names, counts, state counts)."""
    root = Path(a.root)
    runs = sorted((root / 'colab-original' / 'equal-steps').glob('*/run-*.json'))
    if not runs:
        raise SystemExit('no Colab run-*.json found to compare against')
    expect = json.loads(runs[0].read_text())
    local = sorted(str(p) for p in Path(colab.DEFAULT['data']).glob('train-r*.npz'))
    ok = local == expect['shards']
    print(f'train shards: local {len(local)} vs Colab {len(expect["shards"])} -> {"identical names" if ok else "DIFFERENT"}')
    from assignment.training.training.mapped_shards import inspect_shards, KEYS
    states = {}
    for split in ('train', 'val'):
        _, desc = inspect_shards(colab.DEFAULT['data'], split)
        states[split] = sum(d['seed']['shape'][0] for d in desc)
    print(f'train states: local {states["train"]} vs Colab {expect["train_states"]}; val states (all scenes): {states["val"]}')
    same = ok and states['train'] == expect['train_states']
    for r in runs[1:]:
        other = json.loads(r.read_text())
        same &= other['shards'] == expect['shards'] and other['train_states'] == expect['train_states']
    print('OK: same training data as the Colab runs' if same else 'MISMATCH: do not train until this is explained')
    sys.exit(not same)


def cmd_run(a):
    names = BATCHES[a.batch_id] if a.batch_id else a.variants
    if not names:
        raise SystemExit('run needs --batch-id or --variants')
    for n in names:
        if n not in VARIANTS:
            raise SystemExit(f'unknown variant {n}')
    sys.exit(schedule(a.root, names, 'screen', a.jobs, a.data_device, a.bench, a.force_jobs))


def eligible_rows(report):
    return {k: v for k, v in report['results'].items() if k not in ('released',)}


def cmd_select(a):
    from assignment.training.training.durable_checkpoint import sha256
    root = Path(a.root)
    rep_path = Path(a.report)
    report = json.loads(rep_path.read_text())
    inputs = json.loads((rep_path.parent / 'inputs.json').read_text())
    if inputs['split'] != 'select':
        raise SystemExit('selection must use the select split, never the reserved test split')
    stale = [m['name'] for m in inputs['models'] if m['name'] != 'released' and sha256(m['path']) != m['sha256']]
    if stale:
        raise SystemExit(f'report is STALE for {stale}: those checkpoints changed after it was written. Re-run evaluate.')
    results = eligible_rows(report)
    rel = report['results']['released']
    from assignment.training.training import train_wm_strategies as T
    rows = []
    for name, r in results.items():
        vdir = root / 'equal-steps' / name
        step = valid_state_step(vdir)
        args = T.build_parser().parse_args([*VARIANTS[name].argv(), *colab.common(colab.read_config(root)),
                                            '--steps', '5000', '--out', 'x'])
        win = T.compute_profile(args)['windows_per_step']
        rows.append(dict(variant=name, **{k: r[k] for k in ('h1', 'h4', 'h16', 'mean', 'agree', 'pairwise', 'regret')},
                         state_step=step, extendable=step is not None,
                         windows_per_step=win, planner_cost=PLANNER_ROLLOUT_COST.get(name, 1),
                         beats_released_regret=r['regret'] < rel['regret'], beats_released_h16=r['h16'] < rel['h16']))
    pool = [r for r in rows if r['variant'] != 'self']
    for key, rev in (('regret', False), ('mean', False), ('pairwise', True)):
        for rank, r in enumerate(sorted(pool, key=lambda x: x[key], reverse=rev)):
            r['rank_' + key] = rank + 1
    self_windows = next((x['windows_per_step'] for x in rows if x['variant'] == 'self'),
                        min(x['windows_per_step'] for x in rows))
    for r in pool:
        r['score'] = r['rank_regret'] * 2 + r['rank_mean'] + r['rank_pairwise']   # regret weighted double (the planner's objective)
        r['feasible'] = (r['extendable'] and r['planner_cost'] <= a.max_planner_cost
                         and r['windows_per_step'] <= a.max_window_ratio * self_windows)
    ranked = sorted(pool, key=lambda x: x['score'])
    chosen = [r['variant'] for r in ranked if r['feasible']][:a.top]
    if a.override:
        chosen = [v for v in a.override if v != 'self']
    print(f'{"variant":24} score regret   mean     pairwise extendable feasible beats-released(regret/h16)')
    for r in ranked:
        print(f'{r["variant"]:24} {r["score"]:5} {r["regret"]:.4f} {r["mean"]:.5f} {r["pairwise"]:.4f}   {str(r["extendable"]):9} {str(r["feasible"]):8} '
              f'{r["beats_released_regret"]}/{r["beats_released_h16"]}')
    print(f'released model (step 0): regret {rel["regret"]:.4f} h16 {rel["h16"]:.5f} mean {rel["mean"]:.5f} pairwise {rel["pairwise"]:.4f}')
    gain = [r['variant'] for r in pool if r['beats_released_regret']]
    if not gain:
        print('\nWARNING: no fine-tuned variant beats the released world model on select-split regret at this step. '
              'Extension is then an exploratory bet on the learning curve, not on observed improvement.')
    print('\nRecommended extension set:', chosen, '+ self control' if 'self' not in chosen else '')
    out = root / 'selection.json'
    if a.write:
        if out.exists():
            raise SystemExit(f'{out} exists; selections are never overwritten (use --out)')
        out.write_text(json.dumps(dict(report=str(rep_path), chosen=chosen, override=bool(a.override), rows=rows,
                                       released=rel, any_beats_released=bool(gain)), indent=1))
        print('wrote', out)


def cmd_extend(a):
    root = Path(a.root)
    if a.selection:
        names = json.loads(Path(a.selection).read_text())['chosen']
    elif a.variants == ['all']:
        names = [d.name for d in sorted((root / 'equal-steps').iterdir()) if valid_state_step(d) and d.name in VARIANTS]
        print('all variants with a committed recovery state:', names)
    else:
        names = a.variants
    if not names:
        raise SystemExit('extend needs --selection or --variants')
    names = list(dict.fromkeys(['self', *names]))
    blocked = [n for n in names if not valid_state_step(root / 'equal-steps' / n)]
    if blocked:
        raise SystemExit(f'no recovery state for {blocked}: they cannot be extended from saved state (see '
                         'recovery/RECOVERY.json). Repeat their screen first (run --variants ...) or drop them.')
    sys.exit(schedule(root, names, 'extend', a.jobs, a.data_device, a.bench, a.force_jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('status', 'run', 'select', 'extend', 'verify-data'):
        q = sub.add_parser(name)
        q.add_argument('--root', type=Path, default=Path('runs/wm-local'))
        if name in ('run', 'extend'):
            q.add_argument('--jobs', type=int, default=1, help='variants trained concurrently on the GPU (default 1)')
            q.add_argument('--data-device', choices=('gpu', 'cpu', 'mmap'), default=None,
                           help='storage of the shards for this invocation (default: study.json = mmap)')
            q.add_argument('--bench', type=Path, default=None, help='bench-concurrency JSON, for the memory guard')
            q.add_argument('--force-jobs', action='store_true')
        if name == 'run':
            q.add_argument('--batch-id', choices=sorted(BATCHES))
            q.add_argument('--variants', nargs='+')
        if name == 'select':
            q.add_argument('--report', type=Path, required=True)
            q.add_argument('--top', type=int, default=3)
            q.add_argument('--override', nargs='+', help='choose these instead of the recommendation')
            q.add_argument('--max-planner-cost', type=float, default=1.5,
                           help='exclude variants whose planner rollout costs more than this x the released model')
            q.add_argument('--max-window-ratio', type=float, default=8.,
                           help='exclude variants whose training cost per step exceeds this x self (analytic)')
            q.add_argument('--write', action='store_true', help='write <root>/selection.json')
        if name == 'extend':
            q.add_argument('--selection', type=Path)
            q.add_argument('--variants', nargs='+')
    a = p.parse_args()
    {'status': cmd_status, 'run': cmd_run, 'select': cmd_select, 'extend': cmd_extend,
     'verify-data': cmd_verify_data}[a.cmd](a)


if __name__ == '__main__':
    main()
