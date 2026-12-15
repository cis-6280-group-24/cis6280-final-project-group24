"""Launch the official Stage 5 evaluator for the final-evaluation configurations.

    python -m scripts.final_evaluation.launch list
    python -m scripts.final_evaluation.launch hardware --gpus 0
    python -m scripts.final_evaluation.launch run --config required --gpus 0 --workers auto --dry-run
    python -m scripts.final_evaluation.launch run --config official_planner s4a_goal16 --gpus 0 --workers 8
    python -m scripts.final_evaluation.launch run --config s4a_policy --sample-seeds 0 --gpus 0 --workers 8
    python -m scripts.final_evaluation.launch import-report --config s4a_policy --report <json> --policy-sha256 ... \
        --world-model-sha256 ...

Each configuration runs `python -m assignment.training.planning.evaluate` with the official
arguments (--scenes 300 --sample-seeds 0 2 3 --target-count 4 --horizon 1795) into its own
directory <out-root>/<config>/. The evaluator writes one JSON per sample seed after all 300
scenes of that seed finish; those files are never modified. A rerun of an interrupted
configuration passes only the sample seeds that have no report yet, so completed seeds are
neither repeated nor overwritten (episodes are seeded by scene and sample seed, so a seed's
results do not depend on which other seeds ran in the same process). The evaluator keeps a
seed's episodes in memory until all 300 finish, so an interruption loses the episodes already
finished in the seed that was running; that seed restarts from its first scene.

Every launch writes <config>/launches/<UTC time>/ with command.sh, launch.json (command,
configuration, checkpoint hashes, git commit, hardware, workers), stdout.log and stderr.log.
Configurations run one after another, never concurrently, so they do not share the GPU.
"""
import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading

from . import configs as C
from . import hardware as H
from . import reports as R

REPO = Path(__file__).resolve().parents[2]
EVALUATOR = REPO / 'assignment/training/planning/evaluate.py'
TIMING_LOCK = 'timing_lock.json'


# ----------------------------------------------------------------------------- helpers

def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def git(*args, cwd=REPO):
    try:
        return subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_info():
    status = git('status', '--porcelain', '--untracked-files=no')
    return dict(commit=git('rev-parse', 'HEAD'), branch=git('rev-parse', '--abbrev-ref', 'HEAD'),
                tracked_changes=status.splitlines() if status else [],
                dirty=bool(status), describe=git('describe', '--always', '--dirty'))


def default_data_root():
    """The main checkout, which holds checkpoints/ and dataset/ (worktrees do not)."""
    common = git('rev-parse', '--git-common-dir')
    if common:
        common = Path(common)
        common = common if common.is_absolute() else (REPO / common)
        return common.resolve().parent
    return REPO


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def default_gpus():
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if cvd and all(x.strip().isdigit() for x in cvd.split(',')):
        return cvd
    return '0'


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ----------------------------------------------------------------------------- preflight

def artifact_paths(args):
    root = Path(args.data_root)
    over = dict(official_policy=args.official_policy, s4a_policy=args.s4a_policy,
                world_model=args.world_model, goals=args.goals)
    return {k: Path(over[k] or root / rel).expanduser().resolve() for k, (rel, _) in C.ARTIFACTS.items()}


def check_artifacts(cfgs, paths, args, problems):
    needed = {'world_model'} | {c.policy for c in cfgs} | ({'goals'} if any(c.uses_goals for c in cfgs) else set())
    records = {}
    for key in sorted(needed):
        path, expected = paths[key], C.ARTIFACTS[key][1]
        rec = dict(path=str(path), expected_sha256=expected)
        if not path.is_file():
            problems.append(f'missing {key}: {path} (override with --{key.replace("_", "-")})')
        elif path.stat().st_size == 0:
            problems.append(f'empty {key}: {path}')
        else:
            rec['bytes'] = path.stat().st_size
            if not args.skip_hash:
                rec['sha256'] = sha256(path)
                rec['matches_expected'] = expected is None or rec['sha256'] == expected
                if not rec['matches_expected']:
                    msg = (f'{key} {path} has SHA256 {rec["sha256"][:16]}..., expected {expected[:16]}... '
                           '(the checkpoint the evidence was measured with)')
                    (print(f'WARNING: {msg}') if args.allow_hash_mismatch
                     else problems.append(msg + '; pass --allow-hash-mismatch to evaluate it anyway'))
        records[key] = rec
    return records


def check_evaluator(cfgs, problems):
    if not EVALUATOR.is_file():
        problems.append(f'official evaluator not found at {EVALUATOR}')
        return
    source = EVALUATOR.read_text()
    for c in cfgs:
        if c.kind not in ('df', 'goal') and f"'{c.kind}'" not in source:
            problems.append(f'{c.name}: this checkout\'s evaluator has no --kind {c.kind}; run from the '
                            'sarah/final-evaluation branch (based on sarah/s4a-planner-comparison)')


def check_gpus(gpu_ids, snap, dry_run, problems):
    known = {g['index'] for g in snap['gpus']}
    if not known:
        msg = 'nvidia-smi reports no GPU; the evaluator requires CUDA'
        (print(f'WARNING: {msg}') if dry_run else problems.append(msg))
        return
    for g in gpu_ids:
        if g not in known:
            problems.append(f'GPU {g} not found (nvidia-smi indexes: {sorted(known)})')
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        print('NOTE: CUDA_VISIBLE_DEVICES is set. The evaluator overwrites it in every worker with the --gpus ids, '
              'which are nvidia-smi (physical) indexes.')


def existing_results(cfg, cfg_dir, paths):
    """Completed sample seeds in cfg_dir, or raise SystemExit on foreign / duplicated / corrupt reports."""
    bad = R.unreadable_json(cfg_dir)
    if bad:
        raise SystemExit(f'unreadable JSON in {cfg_dir} (possibly a report cut off by a crash): '
                         f'{", ".join(p.name for p in bad)}. Move it aside after checking it; nothing was launched.')
    imported = R.import_records(cfg_dir)
    done = {}
    for path, report in R.load_reports(cfg_dir):
        reasons = R.mismatches(report, cfg, paths, imported=path.name in imported)
        if reasons:
            raise SystemExit(f'{path} is not a complete official run of {cfg.name}:\n  - ' + '\n  - '.join(reasons)
                             + f'\nMove it out of {cfg_dir} (or use another --out-root); nothing was launched.')
        seed = report['sample_seed']
        if seed in done:
            raise SystemExit(f'two reports for sample seed {seed} in {cfg_dir}: {done[seed]} and {path}')
        done[seed] = path
    return done


# ----------------------------------------------------------------------------- locks

class RunLock:
    """Prevents two launches of the same configuration at once."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        info = dict(pid=os.getpid(), host=socket.gethostname(), started=utc_now().isoformat())
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    held = json.loads(self.path.read_text())
                except (OSError, ValueError):
                    held = {}
                if held.get('host') == info['host'] and isinstance(held.get('pid'), int) and not pid_alive(held['pid']):
                    print(f'Removing stale lock {self.path} (pid {held["pid"]} is not running).')
                    self.path.unlink(missing_ok=True)
                    continue
                raise SystemExit(f'{self.path} exists: another launch is running ({held}). '
                                 'If it is not, delete the file and retry.')
            with os.fdopen(fd, 'w') as f:
                json.dump(info, f)
            return self
        raise SystemExit(f'could not acquire {self.path}')

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def timing_signature(snap, gpu_ids, workers):
    gpus = [g for g in snap['gpus'] if g['index'] in gpu_ids]
    return dict(gpu_names=[g['name'] for g in gpus], gpu_uuids=[g['uuid'] for g in gpus], gpu_count=len(gpu_ids),
                workers=workers, host=snap['host'])


def check_timing_lock(out_root, signature, args):
    """Planners whose agent_s is compared must use the same GPU model, GPU count and workers."""
    path = Path(out_root) / TIMING_LOCK
    if not path.exists():
        return None, path
    lock = json.loads(path.read_text())
    diffs = [k for k in ('gpu_names', 'gpu_count', 'workers') if lock.get(k) != signature.get(k)]
    if lock.get('gpu_uuids') != signature.get('gpu_uuids') and not diffs:
        print('NOTE: same GPU model and workers as the timing lock, but a different physical GPU '
              f"({lock.get('gpu_uuids')} vs {signature.get('gpu_uuids')}).")
    if diffs and not args.ignore_timing_lock:
        raise SystemExit(f'{path} fixes timing conditions {{{", ".join(f"{k}: {lock.get(k)}" for k in diffs)}}} '
                         f'but this launch has {{{", ".join(f"{k}: {signature.get(k)}" for k in diffs)}}}. '
                         'agent_s would not be comparable with the baseline planner. Match them, or pass '
                         '--ignore-timing-lock (the aggregator will then flag the compute ratio).')
    return lock, path


# ----------------------------------------------------------------------------- running

def build_command(cfg, python, paths, seeds, gpus, workers, out_dir):
    cmd = [python, '-m', 'assignment.training.planning.evaluate', str(paths[cfg.policy]),
           '--world-model', str(paths['world_model'])]
    if cfg.uses_goals:
        cmd += ['--kind', cfg.kind, '--goals', str(paths['goals'])]
    cmd += ['--scenes', str(C.OFFICIAL_SCENES), '--sample-seeds', *map(str, seeds),
            '--target-count', str(C.OFFICIAL_TARGET_COUNT), '--horizon', str(C.OFFICIAL_HORIZON),
            '--configs', cfg.configs_json(), '--gpus', gpus, '--workers', str(workers), '--out-dir', str(out_dir)]
    return cmd


def child_env():
    env = dict(os.environ)
    env['MUJOCO_GL'] = 'egl'            # headless rendering (the evaluator's workers also set this)
    env['PYOPENGL_PLATFORM'] = 'egl'
    env['PYTHONUNBUFFERED'] = '1'
    env.setdefault('OMP_NUM_THREADS', '1')  # workers already use 1 torch thread; avoid BLAS oversubscription
    return env


def _pump(stream, sink, echo):
    for line in iter(stream.readline, ''):
        sink.write(line)
        sink.flush()
        echo.write(line)
        echo.flush()
    stream.close()


def run_logged(cmd, env, run_dir):
    """Run cmd in its own process group, tee stdout/stderr to logs; returns the exit code."""
    with open(run_dir / 'stdout.log', 'w') as out, open(run_dir / 'stderr.log', 'w') as err:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, bufsize=1, start_new_session=True)
        threads = [threading.Thread(target=_pump, args=(proc.stdout, out, sys.stdout), daemon=True),
                   threading.Thread(target=_pump, args=(proc.stderr, err, sys.stderr), daemon=True)]
        for t in threads:
            t.start()
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            print('\nInterrupted: stopping the evaluator and its workers ...', file=sys.stderr)
            for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 15), (signal.SIGKILL, 5)):
                try:
                    os.killpg(proc.pid, sig)
                    code = proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
                except ProcessLookupError:
                    code = proc.wait()
                    break
            for t in threads:
                t.join(timeout=5)
            raise
        for t in threads:
            t.join()
        return code


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def plan_workers(cfg, args, snap, gpu_ids, out_root):
    """(workers, how) for cfg. All timing-locked configurations share one count (sized for the most
    demanding planner) so their agent_s are comparable with the baseline planner's."""
    if args.workers != 'auto':
        return int(args.workers), 'manual'
    if cfg.timing_compared:
        lock_path = Path(out_root) / TIMING_LOCK
        if lock_path.exists():
            lock = json.loads(lock_path.read_text())
            if lock.get('gpu_count') == len(gpu_ids):
                return int(lock['workers']), f'auto: reused from {lock_path}'
        kinds = C.GOAL_KINDS
    else:
        kinds = (cfg.kind,)
    workers, limits = H.recommend_workers(kinds, gpu_ids, snap, args.max_workers_per_gpu,
                                          args.ram_per_worker, args.vram_per_worker)
    binding = min((v, k) for k, v in limits.items() if isinstance(v, int))[1]
    return workers, f'auto: min of {limits} (binding: {binding})'


def run_config(cfg, args, paths, artifacts, snap, gpu_ids, out_root):
    cfg_dir = Path(out_root) / cfg.name
    done = existing_results(cfg, cfg_dir, paths) if cfg_dir.exists() else {}
    stage = args.sample_seeds or C.OFFICIAL_SAMPLE_SEEDS
    pending = [s for s in C.OFFICIAL_SAMPLE_SEEDS if s not in done and s in stage]
    print(f'\n=== {cfg.label} {cfg.name}: {cfg.planner}; noise_scale {cfg.noise_scale}')
    if done:
        print(f'    completed sample seeds: {sorted(done)} ({", ".join(p.name for p in done.values())})')
    remaining = [s for s in C.OFFICIAL_SAMPLE_SEEDS if s not in done]
    if not pending:
        if remaining:
            print(f'    requested sample seeds are complete; still missing for an official result: {remaining}')
            return 'partial'
        print('    all official sample seeds are complete; nothing to run.')
        return 'complete'
    if args.sample_seeds:
        print(f'    staged run: sample seeds {pending} now; the configuration stays INCOMPLETE until '
              f'{[s for s in remaining if s not in pending] or "-"} also run')
    workers, how = plan_workers(cfg, args, snap, gpu_ids, out_root)
    cmd = build_command(cfg, args.python, paths, pending, args.gpus, workers, cfg_dir)
    env = child_env()
    signature = timing_signature(snap, gpu_ids, workers)
    if cfg.timing_compared:
        lock, lock_path = check_timing_lock(out_root, signature, args)
    print(f'    workers {workers} ({how}); GPUs {args.gpus}; pending sample seeds {pending}')
    if pending != list(C.OFFICIAL_SAMPLE_SEEDS):
        print('    resuming: only the sample seeds without a report are passed to the evaluator')
    print('    ' + shlex.join(cmd))
    if args.dry_run:
        return 'dry-run'

    cfg_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(cfg_dir / '.launch.lock'):
        if cfg.timing_compared and lock is None:
            write_json(lock_path, dict(signature, established_by=cfg.name, time=utc_now().isoformat()))
            print(f'    timing lock written to {lock_path}')
        started = utc_now()
        run_dir = cfg_dir / 'launches' / started.strftime('%Y%m%dT%H%M%SZ')
        run_dir.mkdir(parents=True, exist_ok=False)
        script = ['#!/usr/bin/env bash', '# Exact command run by scripts/final_evaluation/launch.py', 'set -euo pipefail',
                  f'cd {shlex.quote(str(REPO))}',
                  *(f'export {k}={shlex.quote(env[k])}' for k in ('MUJOCO_GL', 'PYOPENGL_PLATFORM', 'OMP_NUM_THREADS')),
                  shlex.join(cmd), '']
        (run_dir / 'command.sh').write_text('\n'.join(script))
        meta = dict(configuration=asdict(cfg), rubric_label=cfg.label, command=cmd, command_str=shlex.join(cmd),
                    cwd=str(REPO), env={k: env.get(k) for k in ('MUJOCO_GL', 'PYOPENGL_PLATFORM', 'OMP_NUM_THREADS',
                                                                 'CUDA_VISIBLE_DEVICES')},
                    protocol=dict(scenes=C.OFFICIAL_SCENES, sample_seeds=list(C.OFFICIAL_SAMPLE_SEEDS),
                                  target_count=C.OFFICIAL_TARGET_COUNT, horizon=C.OFFICIAL_HORIZON,
                                  split=C.OFFICIAL_SPLIT, start_seed=C.OFFICIAL_START_SEED),
                    pending_sample_seeds=pending, completed_before={str(k): str(v) for k, v in done.items()},
                    gpus=args.gpus, workers=workers, workers_choice=how, timing_signature=signature,
                    timing_lock_ignored=bool(args.ignore_timing_lock), artifacts=artifacts, git=git_info(),
                    hardware=snap, launcher_argv=sys.argv, started=started.isoformat(), status='running')
        write_json(run_dir / 'launch.json', meta)
        print(f'    logs: {run_dir}')
        code = None
        try:
            code = run_logged(cmd, env, run_dir)
            meta['status'] = 'finished' if code == 0 else f'failed (exit {code})'
        except KeyboardInterrupt:
            code, meta['status'] = None, 'interrupted'
            raise
        finally:
            meta.update(exit_code=code, ended=utc_now().isoformat(),
                        elapsed_s=round((utc_now() - started).total_seconds(), 1))
            new = {r['sample_seed']: str(p) for p, r in R.load_reports(cfg_dir) if r['sample_seed'] in pending}
            meta['new_reports'] = new
            write_json(run_dir / 'launch.json', meta)
    missing = [s for s in pending if s not in new]
    if code != 0 or missing:
        print(f'    {cfg.name}: {meta["status"]}; sample seeds still missing: {missing}. Rerun the same command to resume.')
        return 'failed'
    left = [s for s in remaining if s not in pending]
    print(f'    {cfg.name}: sample seeds {pending} done ({meta["elapsed_s"]/3600:.2f} h)'
          + (f'; still missing {left}' if left else '; all official sample seeds complete'))
    return 'partial' if left else 'complete'


# ----------------------------------------------------------------------------- import

def cmd_import(args):
    """Copy an evaluator report produced elsewhere into a configuration directory, with provenance.

    The report is accepted only if its kind, config, task, split, scene list and sample seed match
    the official protocol and this registry, its code commit is one whose evaluator semantics were
    verified equivalent, and the checkpoint SHA256s supplied by its author match the expected ones.
    Its agent_s is kept, but labelled with its own timing source, so it is never compared with
    timings measured here.
    """
    cfg = C.BY_NAME[args.config]
    src = Path(args.report).expanduser().resolve()
    raw = src.read_bytes()
    report = json.loads(raw)
    problems = []
    if not (isinstance(report, dict) and R.REPORT_KEYS <= report.keys()):
        raise SystemExit(f'{src} is not an evaluator report')
    if report['kind'] != cfg.kind:
        problems.append(f"kind {report['kind']!r} != {cfg.kind!r}")
    if report['config'] != cfg.agent:
        problems.append(f"config {report['config']} != {cfg.agent} (exact match required)")
    problems += R.protocol_problems(report, R.official_scene_seeds(REPO))
    code = str(report.get('code') or '')
    if code.endswith('-dirty') and not args.accept_dirty_code:
        problems.append(f'report code {code} had modified tracked files; pass --accept-dirty-code after checking them')
    if cfg.kind not in C.EQUIVALENT_EVALUATOR_COMMITS.get(code.removesuffix('-dirty'), ()):
        problems.append(f'report code {code or "(missing)"} is not a commit verified equivalent for --kind {cfg.kind} '
                        f'({", ".join(c[:7] for c in C.EQUIVALENT_EVALUATOR_COMMITS)})')
    for key, given in ((cfg.policy, args.policy_sha256), ('world_model', args.world_model_sha256)):
        expected = C.ARTIFACTS[key][1]
        if given != expected:
            problems.append(f'{key} SHA256 given as {given}, expected {expected}: ask the report author to run '
                            f'sha256sum on the exact file they evaluated')
    if cfg.uses_goals and args.goals_sha256 != C.ARTIFACTS['goals'][1]:
        problems.append(f"goals SHA256 given as {args.goals_sha256}, expected {C.ARTIFACTS['goals'][1]}")
    out_root = Path(args.out_root or Path(args.data_root) / 'runs/final_evaluation').resolve()
    cfg_dir = out_root / cfg.name
    if cfg_dir.exists():
        done = existing_results(cfg, cfg_dir, artifact_paths(args))
        if report['sample_seed'] in done:
            problems.append(f"sample seed {report['sample_seed']} already has a report: {done[report['sample_seed']]}")
    dest = cfg_dir / src.name
    if dest.exists():
        problems.append(f'{dest} already exists')
    if problems:
        raise SystemExit('Import refused; nothing was written:\n  - ' + '\n  - '.join(problems))
    now = utc_now()
    rec_dir = cfg_dir / 'imports' / now.strftime('%Y%m%dT%H%M%SZ')
    record = dict(report_file=src.name, source_path=str(src), source_sha256=hashlib.sha256(raw).hexdigest(),
                  sample_seed=report['sample_seed'], code=code, imported=now.isoformat(), note=args.note,
                  asserted_sha256={cfg.policy: args.policy_sha256, 'world_model': args.world_model_sha256,
                                   **({'goals': args.goals_sha256} if cfg.uses_goals else {})},
                  timing=dict(gpu_names=[args.timing_gpu] if args.timing_gpu else [], gpu_count=args.timing_gpu_count,
                              workers=args.timing_workers, host=args.timing_host,
                              note='Measured outside this workflow; never compared with launches here.'),
                  record_path=str(rec_dir / 'import.json'), launcher_argv=sys.argv, git=git_info())
    if args.dry_run:
        print(json.dumps(record, indent=2))
        print(f'Dry run: would copy {src} -> {dest}')
        return
    rec_dir.mkdir(parents=True, exist_ok=False)
    dest.write_bytes(raw)  # byte-for-byte copy of the original report
    write_json(rec_dir / 'import.json', record)
    print(f'Imported {src.name} as sample seed {report["sample_seed"]} of {cfg.name}; provenance: {rec_dir}/import.json')


# ----------------------------------------------------------------------------- CLI

def cmd_list(_args):
    for c in C.CONFIGS:
        print(f"{c.label:3} {c.name:18} {'required' if c.required else 'optional':8} --kind {c.kind:10} {c.configs_json()}")
        print(f'    {c.role}\n    evidence: {c.evidence}')


def cmd_hardware(args):
    snap = H.snapshot(args.python if args.software else None)
    print(H.describe(snap))
    gpu_ids = [int(g) for g in args.gpus.split(',')]
    w, limits = H.recommend_workers(C.GOAL_KINDS, gpu_ids, snap, args.max_workers_per_gpu,
                                    args.ram_per_worker, args.vram_per_worker)
    print(f'recommended --workers on GPUs {args.gpus} (one count for every timing-locked configuration): {w}\n'
          f'  limits {limits}\n  These are estimates; measure with bench_workers.py before going above 8.')
    if args.software:
        print('software:', json.dumps(snap.get('software')))


def cmd_run(args):
    cfgs = C.resolve(args.config)
    gpu_ids = [int(g) for g in args.gpus.split(',')]
    out_root = Path(args.out_root or Path(args.data_root) / 'runs/final_evaluation').resolve()
    paths = artifact_paths(args)
    problems = []
    check_evaluator(cfgs, problems)
    if not Path(args.python).exists():
        problems.append(f'python interpreter not found: {args.python}')
    artifacts = check_artifacts(cfgs, paths, args, problems)
    snap = H.snapshot(None if args.dry_run else args.python)
    check_gpus(gpu_ids, snap, args.dry_run, problems)
    if not args.dry_run:
        sw = snap.get('software', {})
        if not sw.get('cuda_available'):
            problems.append(f'torch in {args.python} cannot use CUDA: {sw}')
        busy = [p for p in snap['gpu_processes']
                if any(g['uuid'] == p['gpu_uuid'] and g['index'] in gpu_ids for g in snap['gpus'])]
        if busy and any(c.timing_compared for c in cfgs) and not args.allow_busy_gpu:
            problems.append(f'other compute processes are on the selected GPU(s): {busy}. They would inflate agent_s; '
                            'stop them or pass --allow-busy-gpu.')
    print(H.describe(snap))
    print(f'repository: {REPO} @ {git("describe", "--always", "--dirty")}\ndata root: {args.data_root}\n'
          f'results: {out_root}')
    if problems:
        raise SystemExit('Preflight failed; nothing was launched:\n  - ' + '\n  - '.join(problems))
    outcomes = {}
    for cfg in cfgs:
        outcomes[cfg.name] = run_config(cfg, args, paths, artifacts, snap, gpu_ids, out_root)
        if outcomes[cfg.name] == 'failed' and not args.keep_going:
            break
    print('\nSummary: ' + ', '.join(f'{k}={v}' for k, v in outcomes.items()))
    if args.dry_run:
        print('Dry run: nothing was launched and nothing was written.')
    if 'failed' in outcomes.values():
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='show the configurations')

    def sizing(sp):
        sp.add_argument('--gpus', default=default_gpus(), help='comma-separated nvidia-smi GPU indexes (default: '
                        '$CUDA_VISIBLE_DEVICES or 0)')
        sp.add_argument('--python', default=sys.executable, help='interpreter that runs the evaluator')
        sp.add_argument('--max-workers-per-gpu', type=int, default=H.DEFAULT_MAX_WORKERS_PER_GPU)
        sp.add_argument('--ram-per-worker', type=float, default=None, help='GiB; overrides the estimate')
        sp.add_argument('--vram-per-worker', type=float, default=None, help='GiB; overrides the estimate')

    hw = sub.add_parser('hardware', help='show detected hardware and recommended worker counts')
    sizing(hw)
    hw.add_argument('--software', action='store_true', help='also import torch/mujoco to report versions')

    run = sub.add_parser('run', help='launch (or --dry-run) one or more configurations sequentially')
    sizing(run)
    run.add_argument('--config', nargs='+', required=True, help="names from 'list', or 'required' (A, B, C); optional experiments must be named")
    run.add_argument('--workers', default='auto', help="integer, or 'auto' (planners share one count)")
    run.add_argument('--data-root', default=str(default_data_root()),
                     help='checkout holding checkpoints/ and dataset/ (default: the main worktree)')
    run.add_argument('--out-root', default=None, help='default: <data-root>/runs/final_evaluation')
    run.add_argument('--official-policy', help='override the official policy checkpoint path')
    run.add_argument('--s4a-policy', help="override Jilu's s4a policy checkpoint path")
    run.add_argument('--world-model', help='override the world-model checkpoint path')
    run.add_argument('--goals', help='override goals.npz')
    run.add_argument('--dry-run', action='store_true', help='print the commands; launch and write nothing')
    run.add_argument('--skip-hash', action='store_true', help='do not compute checkpoint SHA256s')
    run.add_argument('--allow-hash-mismatch', action='store_true')
    run.add_argument('--ignore-timing-lock', action='store_true')
    run.add_argument('--allow-busy-gpu', action='store_true')
    run.add_argument('--keep-going', action='store_true', help='continue with the next configuration after a failure')
    run.add_argument('--sample-seeds', type=int, nargs='+', choices=C.OFFICIAL_SAMPLE_SEEDS, default=None,
                     help='staged run: only these official sample seeds now (e.g. 0 to check B first); '
                          'the configuration stays INCOMPLETE until all of 0 2 3 exist')

    imp = sub.add_parser('import-report', help="add an evaluator report produced elsewhere (e.g. Jilu's B300 seed 0)")
    imp.add_argument('--config', required=True, choices=list(C.BY_NAME))
    imp.add_argument('--report', required=True, help='the original evaluator JSON')
    imp.add_argument('--policy-sha256', required=True, help='SHA256 of the policy file the author evaluated')
    imp.add_argument('--world-model-sha256', required=True, help='SHA256 of the world model the author evaluated')
    imp.add_argument('--goals-sha256', help='SHA256 of goals.npz (goal planners only)')
    imp.add_argument('--timing-gpu', help="the author's GPU model (provenance only)")
    imp.add_argument('--timing-gpu-count', type=int)
    imp.add_argument('--timing-workers', type=int)
    imp.add_argument('--timing-host')
    imp.add_argument('--note', default='')
    imp.add_argument('--accept-dirty-code', action='store_true')
    imp.add_argument('--data-root', default=str(default_data_root()))
    imp.add_argument('--out-root', default=None)
    imp.add_argument('--official-policy')
    imp.add_argument('--s4a-policy')
    imp.add_argument('--world-model')
    imp.add_argument('--goals')
    imp.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    workers = getattr(args, 'workers', 'auto')
    if workers != 'auto' and not (str(workers).isdigit() and int(workers) > 0):
        p.error("--workers must be a positive integer or 'auto'")
    {'list': cmd_list, 'hardware': cmd_hardware, 'run': cmd_run, 'import-report': cmd_import}[args.command](args)


if __name__ == '__main__':
    main()
