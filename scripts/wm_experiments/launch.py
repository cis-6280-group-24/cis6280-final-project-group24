"""Launcher for the world-model training study on one large GPU (written for a 96 GB card).

Subcommands (run from the repository root as `python -m scripts.wm_experiments.launch ...`):

  list        variants and suites
  bench       throughput and peak-memory benchmark: train_wm_strategies --calibrate-only for every
              variant x batch size (one subprocess each, so an out-of-memory batch only loses that
              point); writes <root>/bench/bench.json
  recommend   common batch size and number of concurrent runs from bench.json
  run         train a suite: --phase screen (first --screen-steps of an --extend-steps run) or
              --phase extend (resume the same runs to --extend-steps); --budget steps (equal steps)
              or --budget compute (equal measured training time, step counts from bench.json)
  status      progress of every run under <root>
  evaluate    score released + trained checkpoints on the scene-disjoint test split
              (evaluate_wm_strategies) and draw the per-state figures (visualize_wm_strategies)
  aggregate   tables and comparison figures across runs (scripts/wm_experiments/aggregate.py)

Design:
  * A screen run IS the beginning of its extended run: both use --steps <extend> (so the cosine
    learning-rate schedule and warmup are those of the extended run) and the screen stops with
    --stop-at <screen>. Extending is a plain --resume, bit-for-bit the same as an uninterrupted run.
  * Equal compute: the time budget is <extend-steps> x the measured seconds per step of the
    reference variant (self forcing, the Stage 4 objective), and each variant gets
    floor(budget / its own seconds per step) steps, all from the same bench.json (measured alone on
    the GPU, so concurrent runs do not distort it). The step counts are then fixed, so resuming and
    running several jobs at once do not change them.
  * Every run evaluates on the "select" val scenes only; the "test" scenes are scored only by
    `evaluate`. Train and val scenes are disjoint (train_wm_strategies refuses overlap).
  * Nothing is overwritten: finished phases are skipped, interrupted runs resume from last.pt.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.wm_experiments.suites import COMPUTE_REFERENCE, SUITES, VARIANTS, resolve

TRAIN = 'assignment.training.training.train_wm_strategies'
EVALUATE = 'assignment.training.training.evaluate_wm_strategies'
VISUALIZE = 'assignment.training.training.visualize_wm_strategies'
DEFAULTS = dict(data='dataset/onpolicy-smwm-c3', init='checkpoints/jepa/smwm-c3/model.pt',
                goals='dataset/goals/scripted-val300-every80/goals.npz')
BUDGET_DIRS = dict(steps='equal-steps', compute='equal-compute')
BATCHES = (128, 256, 512, 1024, 2048)


# ----------------------------------------------------------------------------------------------- helpers

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def common_args(a, batch):
    return ['--data', str(a.data), '--init', str(a.init), '--goals', str(a.goals), '--batch', str(batch),
            '--lr', str(a.lr), '--warmup', str(a.warmup), '--horizon', str(a.horizon), '--seed', str(a.seed),
            '--test-fraction', str(a.test_fraction), '--precision', a.precision, '--device', 'cuda',
            '--data-device', a.data_device]


def read_log(run_dir):
    path = run_dir / 'train-log.jsonl'
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut by a kill; the run resumes from last.pt
    return rows


def last_step(run_dir):
    return max((r['step'] for r in read_log(run_dir) if 'step' in r and 'eval' not in r), default=0)


def eval_at(run_dir, step):
    for r in read_log(run_dir):
        if 'eval' in r and r['step'] == step:
            return r['eval']
    return None


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    """Exclusive lock per run directory; a lock left by a dead process is removed."""

    def __init__(self, run_dir):
        self.path = run_dir / '.launch.lock'

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    pid = int(self.path.read_text().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid and pid_alive(pid):
                    return False
                self.path.unlink(missing_ok=True)
                continue
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        return False

    def release(self):
        self.path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------------- bench

def bench_path(root):
    return root / 'bench' / 'bench.json'


def load_bench(root):
    path = bench_path(root)
    if not path.exists():
        raise SystemExit(f'{path} not found; run `launch bench` first')
    return json.loads(path.read_text())


def cmd_bench(a):
    variants = resolve(a.suite)
    out = bench_path(a.root)
    data = json.loads(out.read_text()) if out.exists() else dict(points={})
    points = data['points']
    for v in variants:
        for b in a.batches:
            key = f'{v.name}@{b}'
            if key in points and not a.redo:
                continue
            cmd = [sys.executable, '-m', TRAIN, *v.argv(), *common_args(a, b), '--out', str(a.root / 'bench' / 'tmp'),
                   '--calibrate-only', '--calibrate-steps', str(a.calibrate_steps), '--steps', str(a.extend_steps)]
            print(' '.join(cmd), flush=True)
            if a.dry_run:
                continue
            r = subprocess.run(cmd, capture_output=True, text=True, env=gpu_env(a))
            rows = [json.loads(x) for x in r.stdout.splitlines() if x.startswith('{')]
            if r.returncode == 3 or (rows and rows[-1].get('oom')):
                points[key] = dict(variant=v.name, batch=b, oom=True)
            elif r.returncode == 0 and rows:
                points[key] = dict(variant=v.name, **rows[-1])
            else:
                points[key] = dict(variant=v.name, batch=b, error=(r.stderr or r.stdout)[-2000:])
            print(json.dumps(points[key]), flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            data.update(updated=time.strftime('%Y-%m-%dT%H:%M:%S'), commit=git_commit())
            out.write_text(json.dumps(data, indent=1))  # after every point: an interrupted bench keeps its results
    if not a.dry_run:
        print(json.dumps(recommend(data, variants, a.mem_fraction, a.max_concurrency), indent=1))


def recommend(data, variants, mem_fraction=.85, max_concurrency=3, efficiency=.9):
    """Per variant: the smallest batch reaching `efficiency` of its best measured samples/s without OOM
    and within mem_fraction of the GPU. Common batch: the smallest of those (every variant must train
    with the same batch for a fair comparison). Concurrency: how many of the largest runs at the
    common batch fit in mem_fraction of the GPU, capped at max_concurrency (several runs share the
    SMs, so more concurrency mainly helps the small sequential kernels of self forcing)."""
    per, total = {}, None
    for v in variants:
        pts = [p for p in data['points'].values() if p['variant'] == v.name and 'sec_per_step' in p]
        if not pts:
            per[v.name] = dict(batch=None, reason='no successful bench points')
            continue
        total = pts[0].get('total_gib', total)
        fits = [p for p in pts if not total or p['peak_reserved_gib'] <= mem_fraction * total]
        if not fits:
            per[v.name] = dict(batch=None, reason='every batch exceeds the memory limit')
            continue
        best = max(p['samples_per_s'] for p in fits)
        pick = min((p for p in fits if p['samples_per_s'] >= efficiency * best), key=lambda p: p['batch'])
        per[v.name] = dict(batch=pick['batch'], samples_per_s=pick['samples_per_s'],
                           sec_per_step=pick['sec_per_step'], peak_reserved_gib=pick['peak_reserved_gib'])
    batches = [x['batch'] for x in per.values() if x.get('batch')]
    common = min(batches) if batches else None
    peaks = [p['peak_reserved_gib'] for p in data['points'].values()
             if p.get('batch') == common and 'peak_reserved_gib' in p and p['variant'] in per]
    concurrency = 1
    if total and peaks:
        concurrency = max(1, min(max_concurrency, int(mem_fraction * total // max(peaks))))
    return dict(common_batch=common, concurrency=concurrency, gpu_total_gib=total, per_variant=per,
                note='Learning rate is not rescaled automatically; batch 256 / lr 1e-4 are the Stage 4 values.')


def cmd_recommend(a):
    print(json.dumps(recommend(load_bench(a.root), resolve(a.suite), a.mem_fraction, a.max_concurrency), indent=1))


# ----------------------------------------------------------------------------------------------- run

def gpu_env(a):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), PYTHONUNBUFFERED='1')


def resolve_batch(a, variants):
    if a.batch != 'auto':
        return int(a.batch)
    rec = recommend(load_bench(a.root), variants, a.mem_fraction, a.max_concurrency)
    if not rec['common_batch']:
        raise SystemExit('bench.json has no usable batch for these variants')
    return rec['common_batch']


def resolve_concurrency(a, variants, batch):
    if a.concurrency != 'auto':
        return int(a.concurrency)
    if not bench_path(a.root).exists():
        return 1
    data = load_bench(a.root)
    peaks = [p['peak_reserved_gib'] for p in data['points'].values()
             if p.get('batch') == batch and 'peak_reserved_gib' in p and p['variant'] in {v.name for v in variants}]
    total = next((p['total_gib'] for p in data['points'].values() if 'total_gib' in p), None)
    if not peaks or not total:
        return 1
    return max(1, min(a.max_concurrency, int(a.mem_fraction * total // max(peaks))))


def plan_steps(a, variants, batch):
    """{variant: (extend_steps, screen_steps, eval_every)} for the chosen budget."""
    if a.budget == 'steps':
        return {v.name: (a.extend_steps, a.screen_steps, a.eval_every) for v in variants}
    pts = load_bench(a.root)['points']

    def sec(name):
        p = pts.get(f'{name}@{batch}')
        if not p or 'sec_per_step' not in p:
            raise SystemExit(f'bench.json has no time for {name} at batch {batch}; run `launch bench` for it')
        return p['sec_per_step']
    budget = a.extend_steps * sec(COMPUTE_REFERENCE)
    out = {}
    for v in variants:
        ext = max(1, int(budget // sec(v.name)))
        screen = max(1, min(ext, round(ext * a.screen_steps / a.extend_steps)))
        out[v.name] = (ext, screen, max(1, ext // 20))
    return out


def build_jobs(a, variants, batch, steps):
    base = a.root / BUDGET_DIRS[a.budget]
    jobs = []
    for v in variants:
        ext, screen, every = steps[v.name]
        run_dir = base / v.name
        target = screen if a.phase == 'screen' else ext
        done = last_step(run_dir)
        if done >= target or (a.phase == 'extend' and (run_dir / 'final.pt').exists()):
            print(f'skip {v.name}: already at step {done} >= {target}', flush=True)
            continue
        if a.phase == 'extend' and not (run_dir / 'last.pt').exists():
            print(f'skip {v.name}: no screen run to extend (run --phase screen first)', flush=True)
            continue
        cmd = [sys.executable, '-m', TRAIN, *v.argv(), *common_args(a, batch), '--out', str(run_dir),
               '--steps', str(ext), '--eval-every', str(every), '--save-every', str(every),
               '--log-every', str(max(1, min(50, every)))]
        if a.phase == 'screen':
            cmd += ['--stop-at', str(screen)]
        if (run_dir / 'last.pt').exists():
            cmd.append('--resume')
        jobs.append(dict(variant=v.name, run_dir=run_dir, cmd=cmd, target=target, screen=screen, extend=ext))
    return jobs


def screen_ranking(a, variants):
    """Variants ordered by select-split regret at the end of their screen (lower is better)."""
    base = a.root / BUDGET_DIRS[a.budget]
    scored = []
    for v in variants:
        launch = base / v.name / 'launch.json'
        if not launch.exists():
            continue
        screen = json.loads(launch.read_text())['screen_steps']
        ev = eval_at(base / v.name, screen)
        if ev is not None:
            scored.append((ev['regret'], v.name))
    return [name for _, name in sorted(scored)]


def cmd_run(a):
    variants = resolve(a.suite)
    if a.phase == 'extend' and a.top:
        ranked = screen_ranking(a, variants)
        keep = set(ranked[:a.top]) | {COMPUTE_REFERENCE}
        print(f'extending the top {a.top} by screen regret (+ control {COMPUTE_REFERENCE}): '
              f'{[n for n in ranked if n in keep]}', flush=True)
        variants = [v for v in variants if v.name in keep]
    batch = resolve_batch(a, variants)
    steps = plan_steps(a, variants, batch)
    concurrency = resolve_concurrency(a, variants, batch)
    jobs = build_jobs(a, variants, batch, steps)
    print(json.dumps(dict(phase=a.phase, budget=a.budget, batch=batch, concurrency=concurrency,
                          jobs=[j['variant'] for j in jobs])), flush=True)
    for j in jobs:
        print(' '.join(j['cmd']), flush=True)
    if a.dry_run or not jobs:
        return
    record_inputs(a)
    with open(a.root / 'launches.jsonl', 'a') as f:
        f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), commit=git_commit(), phase=a.phase,
                                budget=a.budget, batch=batch, concurrency=concurrency, gpu=a.gpu,
                                jobs={j['variant']: j['cmd'] for j in jobs})) + '\n')
    pending, running, failed = list(jobs), [], []
    while pending or running:
        while pending and len(running) < concurrency:
            j = pending.pop(0)
            lock = RunLock(j['run_dir'])
            if not lock.acquire():
                print(f'skip {j["variant"]}: another launcher holds {lock.path}', flush=True)
                continue
            j['run_dir'].mkdir(parents=True, exist_ok=True)
            launch = j['run_dir'] / 'launch.json'
            if not launch.exists():
                launch.write_text(json.dumps(dict(variant=j['variant'], budget=a.budget, batch=batch,
                                                  extend_steps=j['extend'], screen_steps=j['screen'],
                                                  note=VARIANTS[j['variant']].note), indent=1))
            log = open(j['run_dir'] / f'launcher-{a.phase}.log', 'a')
            j.update(lock=lock, log=log, t0=time.time(),
                     proc=subprocess.Popen(j['cmd'], stdout=log, stderr=subprocess.STDOUT, env=gpu_env(a)))
            print(f'start {j["variant"]} (pid {j["proc"].pid})', flush=True)
            running.append(j)
        time.sleep(5)
        for j in list(running):
            code = j['proc'].poll()
            if code is None:
                continue
            running.remove(j)
            j['log'].close()
            j['lock'].release()
            minutes = (time.time() - j['t0']) / 60
            if code != 0:
                failed.append(j['variant'])
                print(f'FAILED {j["variant"]} (exit {code}, {minutes:.1f} min); see {j["log"].name}', flush=True)
                continue
            if a.phase == 'screen':
                latest = j['run_dir'] / 'latest.pt'
                if latest.exists() and not (j['run_dir'] / 'screen.pt').exists():
                    shutil.copy2(latest, j['run_dir'] / 'screen.pt')  # latest.pt is the stop-at evaluation
            print(f'done {j["variant"]} ({minutes:.1f} min)', flush=True)
    if failed:
        raise SystemExit(f'{len(failed)} run(s) failed: {failed}; rerun the same command to resume them')


def record_inputs(a):
    path = a.root / 'inputs.json'
    if path.exists():
        return
    a.root.mkdir(parents=True, exist_ok=True)
    shards = sorted(Path(a.data).glob('*.npz'))
    path.write_text(json.dumps(dict(
        init=str(a.init), init_sha256=sha256(a.init), goals=str(a.goals), goals_sha256=sha256(a.goals),
        data=str(a.data), shards=len(shards), shard_bytes=sum(s.stat().st_size for s in shards),
        commit=git_commit(), python=sys.version.split()[0]), indent=1))


# ----------------------------------------------------------------------------------------------- status / evaluate

def cmd_status(a):
    for budget, sub in BUDGET_DIRS.items():
        base = a.root / sub
        if not base.exists():
            continue
        print(f'[{sub}]')
        for run_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            launch = json.loads((run_dir / 'launch.json').read_text()) if (run_dir / 'launch.json').exists() else {}
            step = last_step(run_dir)
            evals = [r for r in read_log(run_dir) if 'eval' in r]
            last = evals[-1] if evals else None
            lock = run_dir / '.launch.lock'
            state = ('final' if (run_dir / 'final.pt').exists() else
                     'running' if lock.exists() else
                     'screened' if step >= launch.get('screen_steps', math.inf) else 'partial')
            msg = f'  {run_dir.name:24s} {state:8s} step {step:>6}/{launch.get("extend_steps", "?")}'
            if last:
                e = last['eval']
                msg += f'  select@{last["step"]}: regret {e["regret"]:.3f} agree {e["agree"]:.3f} h16 {e["h16"]:.4f}'
            print(msg)


def cmd_evaluate(a):
    base = a.root / BUDGET_DIRS[a.budget]
    ckpt = {'screen': 'screen.pt', 'final': 'final.pt', 'selected': 'model.pt'}[a.which]
    models = [('released', Path(a.init))]
    for v in resolve(a.suite):
        path = base / v.name / ckpt
        if path.exists():
            models.append((v.name, path))
        else:
            print(f'skip {v.name}: {path} missing', flush=True)
    out = base / f'eval-{a.which}-{a.split}.json'
    specs = [x for name, path in models for x in ('--model', f'{name}={path}')]
    cmds = []
    if not out.exists():
        cmds.append([sys.executable, '-m', EVALUATE, '--data', str(a.data), '--goals', str(a.goals), *specs,
                     '--split', a.split, '--out', str(out)])
    fig = base / f'figures-{a.which}-{a.split}'
    if not fig.exists() and len(models) > 1:
        # The per-state figures take at most 8 models: released plus the first 7 in suite order.
        fig_specs = [x for name, path in models[:8] for x in ('--model', f'{name}={path}')]
        cmds.append([sys.executable, '-m', VISUALIZE, '--data', str(a.data), '--goals', str(a.goals), *fig_specs,
                     '--split', a.split, '--out', str(fig)])
    for cmd in cmds:
        print(' '.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True, env=gpu_env(a))


def cmd_aggregate(a):
    from scripts.wm_experiments.aggregate import aggregate
    aggregate(a.root, a.out or a.root / 'report')


def cmd_list(a):
    for name, v in VARIANTS.items():
        print(f'{name:24s} {" ".join(v.argv()):90s} {v.note}')
    for name, names in SUITES.items():
        print(f'suite {name}: {", ".join(names)}')


# ----------------------------------------------------------------------------------------------- CLI

def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def add(name, fn, help_):
        q = sub.add_parser(name, help=help_)
        q.set_defaults(fn=fn)
        return q

    def common(q, suite=True):
        q.add_argument('--root', type=Path, default=Path('runs/wm-study'))
        if suite:
            q.add_argument('--suite', nargs='+', default=['priority'], help='Suite and/or variant names')
        q.add_argument('--data', type=Path, default=Path(DEFAULTS['data']))
        q.add_argument('--init', type=Path, default=Path(DEFAULTS['init']),
                       help='Start checkpoint for every run (default: the released finetuned world model)')
        q.add_argument('--goals', type=Path, default=Path(DEFAULTS['goals']))
        q.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES for every subprocess')
        q.add_argument('--lr', type=float, default=1e-4)
        q.add_argument('--warmup', type=int, default=250, help='Warmup steps (default suits 1k/5k runs)')
        q.add_argument('--horizon', type=int, default=16)
        q.add_argument('--seed', type=int, default=0)
        q.add_argument('--test-fraction', type=float, default=.5)
        q.add_argument('--precision', choices=('auto', 'fp32'), default='auto',
                       help='auto = bfloat16 autocast with fp32 weights (mixed precision)')
        q.add_argument('--data-device', choices=('gpu', 'cpu'), default='gpu',
                       help='cpu keeps the train shards in pinned host memory and copies one batch per step '
                            '(small GPUs, e.g. 8 GB); results are identical, only speed changes')
        q.add_argument('--screen-steps', type=int, default=1000)
        q.add_argument('--extend-steps', type=int, default=5000)
        q.add_argument('--mem-fraction', type=float, default=.85, help='Usable fraction of GPU memory')
        q.add_argument('--max-concurrency', type=int, default=3)
        q.add_argument('--dry-run', action='store_true', help='Print the commands without running them')

    common(add('list', cmd_list, 'variants and suites'), suite=False)
    q = add('bench', cmd_bench, 'throughput and memory benchmark')
    common(q)
    q.add_argument('--batches', type=int, nargs='+', default=list(BATCHES))
    q.add_argument('--calibrate-steps', type=int, default=20)
    q.add_argument('--redo', action='store_true', help='Re-measure points already in bench.json')
    common(add('recommend', cmd_recommend, 'batch size and concurrency from bench.json'))
    q = add('run', cmd_run, 'train a suite')
    common(q)
    q.add_argument('--phase', choices=('screen', 'extend'), required=True)
    q.add_argument('--budget', choices=tuple(BUDGET_DIRS), default='steps')
    q.add_argument('--batch', default='256', help="Integer, or 'auto' for bench.json's common batch")
    q.add_argument('--concurrency', default='auto', help="Concurrent runs on the GPU, or 'auto' (from bench.json)")
    q.add_argument('--eval-every', type=int, default=250, help='Equal-steps evaluation interval (select split)')
    q.add_argument('--top', type=int, default=None, help='--phase extend: only the K best screen runs (+ control)')
    q = add('status', cmd_status, 'progress of every run')
    common(q, suite=False)
    q = add('evaluate', cmd_evaluate, 'test-split evaluation and figures')
    common(q)
    q.add_argument('--budget', choices=tuple(BUDGET_DIRS), default='steps')
    q.add_argument('--which', choices=('screen', 'final', 'selected'), default='final',
                   help='screen.pt (end of screen), final.pt (end of run, unselected) or model.pt (best select regret)')
    q.add_argument('--split', choices=('test', 'select'), default='test')
    q = add('aggregate', cmd_aggregate, 'tables and figures')
    common(q, suite=False)
    q.add_argument('--out', type=Path, default=None)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
