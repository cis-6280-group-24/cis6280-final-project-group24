#!/usr/bin/env python3
"""Manually launched overnight evaluations. No training and no altered evaluator semantics."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import itertools
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np

from assignment.training.training.durable_checkpoint import atomic_json, sha256
from scripts.wm_experiments.closed_loop import check as checkpoint_check

REPO = Path(__file__).resolve().parents[2]
PROJECT = REPO.parents[1] if REPO.parent.name == '.worktrees' else REPO
FINAL = REPO  # Integrated evaluator; no sibling source checkout required.
from scripts.final_evaluation import configs as C, reports as R

HISTORY = PROJECT / 'runs/dev_eval/wm-planners-20261212-154104'
STUDY = REPO / 'runs/wm-local'
DEFAULT_OUT = PROJECT / 'runs/wm-overnight-priority-v1'
RULE = dict(version=1, bootstrap_seed=6280, bootstrap_reps=10000, compute_limit=3.0,
            minimum_gain=0.10, confidence=0.95,
            teacher='Require positive gains on BOTH subsets, combined gain >=0.10 and paired CI lower bound >0 versus sequential/released.',
            sequential='Require positive gains on BOTH subsets, combined gain >=0.10 and paired CI lower bound >0 versus original/released.',
            policy='Keep the planner only if the same evidence thresholds hold versus s4a policy-only; otherwise choose eligible policy-only.',
            exclusion='Verified artifacts/configuration required. Compute ratio <=3 on EACH subset and combined; confirmation and official timing must match physical GPU and 10 workers.',
            fallback='If comparator is ineligible, choose the highest combined mean among eligible non-teacher choices; teacher still requires its direct evidence test. Exact ties prefer policy, then original, then sequential/released.',
            teacher_step=5000,
            note='Development timing provenance is retrospective (user command: GPU0, 10 workers). Confirmation/final provenance is recorded before execution. No significance claims from summary-only data.')
CHOICES = ('original_released', 'sequential_released', 'sequential_teacher', 'policy')
BOOT = np.random.default_rng


def log(message):
    print(f'[{datetime.now(timezone.utc).isoformat(timespec="seconds")}] {message}', flush=True)


def read(path):
    return json.loads(Path(path).read_text())


def capture(args, cwd=None):
    return subprocess.check_output(list(map(str, args)), cwd=cwd, text=True).strip()


def commit(repo):
    return capture(['git', 'rev-parse', 'HEAD'], repo)


def frozen_json(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Pinned input/settings changed: {path}; preserve this run and investigate')
    else:
        atomic_json(path, value)



def pin_protocol(path, value):
    """Keep scientific settings immutable; record orchestration repairs separately."""
    path = Path(path)
    if path.exists():
        previous = read(path)
        scientific = lambda v: {k: x for k, x in v.items() if k != 'orchestrator_commit'}
        if scientific(previous) != scientific(value):
            raise RuntimeError(f'Pinned input/settings changed: {path}; preserve this run and investigate')
    else:
        atomic_json(path, value)


def recover_launch_source(directory, path, report):
    """Recover an unfinished manifest only with stdout AND a later launch receipt."""
    records = [(p, read(p)) for p in sorted(Path(directory).glob('launches/*/launch.json'))]
    candidates = []
    sample = report['sample_seed']
    for record_path, rec in records:
        if sample not in rec.get('pending_sample_seeds', []):
            continue
        if rec.get('git', {}).get('commit') != report['code'] or rec.get('git', {}).get('dirty') is not False:
            continue
        command = rec.get('command', [])
        try:
            out_dir = command[command.index('--out-dir') + 1]
            sample_start = command.index('--sample-seeds') + 1
            samples = []
            for token in command[sample_start:]:
                if token.startswith('--'):
                    break
                samples.append(int(token))
            if Path(out_dir).resolve() != Path(directory).resolve() or sample not in samples:
                continue
            started = datetime.fromisoformat(rec['started'])
        except (ValueError, KeyError, IndexError):
            continue
        if started.timestamp() > path.stat().st_mtime:
            continue
        receipts = [p for p, later in records
                    if datetime.fromisoformat(later['started']) > started
                    and later.get('completed_before', {}).get(str(sample)) == str(path)]
        stdout = record_path.parent / 'stdout.log'
        if not receipts or not stdout.is_file():
            continue
        matched = False
        for line in stdout.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if (row.get('sample_seed') == sample and row.get('policy') == report['policy']
                    and row.get('config') == report['config']
                    and all(row.get(k) == v for k, v in report['summary'].items())):
                matched = True
        if not matched:
            continue
        sig = rec.get('timing_signature') or {}
        candidates.append(dict(origin='launch', gpu_uuids=tuple(sig.get('gpu_uuids', [])),
                               gpu_count=sig.get('gpu_count'), workers=rec.get('workers'),
                               record=str(record_path),
                               sha256={k: a.get('sha256') for k, a in rec.get('artifacts', {}).items()},
                               recovery='matching completed stdout summary and later completed_before receipt',
                               evidence={str(p): sha256(p) for p in [record_path, stdout, *receipts]},
                               report_sha256=sha256(path)))
    assert len(candidates) <= 1, f'Ambiguous recovered launch provenance: {path}'
    return candidates[0] if candidates else None


def definitions():
    released = PROJECT / C.ARTIFACTS['world_model'][0]
    s4a = PROJECT / C.ARTIFACTS['s4a_policy'][0]
    def spec(kind, model, policy=s4a, cfg=None):
        return dict(kind=kind, model=str(model), policy=str(policy),
                    config=cfg if cfg is not None else (C.S4A_POLICY_KW if kind == 'df' else C.S4A_GOAL_KW))
    return {
        'original_released': spec('goal', released),
        'sequential_released': spec('sequential', released),
        'sequential_teacher': spec('sequential', STUDY / 'equal-steps/teacher/final.pt'),
        'policy': spec('df', released),
        'A': spec('goal', released, PROJECT / C.ARTIFACTS['official_policy'][0], C.OFFICIAL_PLANNER_KW),
    }


def report_files(directory):
    return R.load_reports(directory)


def validate(path, spec, scenes, sample, expected_code):
    r = read(path)
    assert r['kind'] == spec['kind'], f'Wrong kind: {path}'
    assert r['config'] == spec['config'], f'Wrong inference settings: {path}'
    assert r['task'] == C.OFFICIAL_TASK and r.get('split', 'val') == 'val'
    assert r['sample_seed'] == sample and r['code'] == expected_code, f'Wrong seed/code: {path}'
    for key, wanted in [('policy', spec['policy']), ('world_model', spec['model'])]:
        assert Path(r[key]).resolve() == Path(wanted).resolve(), f'Wrong {key}: {path}'
    if spec['kind'] != 'df':
        assert Path(r['goals']).resolve() == (PROJECT / C.ARTIFACTS['goals'][0]).resolve()
    eps = r['episodes']
    ids = [int(e['scene_seed']) for e in eps]
    assert len(ids) == len(set(ids)) == len(scenes) and set(ids) == set(scenes), f'Incomplete/wrong scene set: {path}'
    assert r['summary']['episodes'] == len(eps)
    for e in eps:
        for key in ('max_placed', 'success', 'final_count', 'ground_falls', 'agent_s'):
            assert key in e and np.isfinite(float(e[key])), f'Invalid episode field {key}: {path}'
        assert 0 <= e['max_placed'] <= 4 and 0 <= e['final_count'] <= 4 and e['agent_s'] > 0
    assert abs(np.mean([e['max_placed'] for e in eps]) - r['summary']['mean_max_placed']) < 1e-8
    return {(sample, int(e['scene_seed'])): e for e in eps}


def physical_gpu():
    row = capture(['nvidia-smi', '-i', '0', '--query-gpu=uuid,name', '--format=csv,noheader']).split(',')
    assert len(row) == 2 and '5090' in row[1], 'GPU0 must be the RTX 5090'
    return row[0].strip()


def idle_guard():
    """Conservative one-time checks before each launch, not a monitor/kill loop."""
    processes = capture(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                         '--format=csv,noheader'])
    if processes:
        raise RuntimeError(f'GPU compute process detected (nothing stopped): {processes}')
    busy = capture(['nvidia-smi', '-i', '0', '--query-gpu=utilization.gpu,memory.used',
                    '--format=csv,noheader,nounits']).split(',')
    if float(busy[0]) > 20 or float(busy[1]) > 4096:
        raise RuntimeError(f'GPU not idle enough to time: utilization/memory={busy}')
    ps = capture(['ps', '-eo', 'pid,args'])
    patterns = ('assignment.training.planning.evaluate', 'train_wm_strategies',
                'scripts.final_evaluation.launch run', 'bench_concurrency')
    competing = [line for line in ps.splitlines() if any(p in line for p in patterns)]
    if competing:
        raise RuntimeError('Competing job detected; nothing stopped: ' + '\n'.join(competing))


def metrics(eps):
    rows = list(eps.values())
    peak = np.array([e['max_placed'] for e in rows])
    out = dict(episodes=len(rows), mean_peak_boxes=float(peak.mean()),
               success=float(np.mean([e['success'] for e in rows])),
               final_stable_stack=float(np.mean([e['final_count'] for e in rows])),
               ground_fall_frequency=float(np.mean([e['ground_falls'] > 0 for e in rows])),
               mean_agent_s=float(np.mean([e['agent_s'] for e in rows])))
    out.update({f'peak_eq{k}': float(np.mean(peak == k)) for k in range(5)})
    out.update({f'final_eq{k}': float(np.mean([e['final_count'] == k for e in rows])) for k in range(5)})
    return out


def paired(a, b):
    """a minus b; bootstrap scene clusters when multiple sample seeds share scenes."""
    assert set(a) == set(b) and a
    keys = sorted(a)
    d = np.array([a[k]['max_placed'] - b[k]['max_placed'] for k in keys], dtype=float)
    scenes = sorted({k[1] for k in keys})
    cluster = np.array([np.mean([d[i] for i, k in enumerate(keys) if k[1] == s]) for s in scenes])
    rng = BOOT(RULE['bootstrap_seed'])
    boot = []
    for start in range(0, RULE['bootstrap_reps'], 250):
        n = min(250, RULE['bootstrap_reps'] - start)
        boot.extend(cluster[rng.integers(len(cluster), size=(n, len(cluster)))].mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(delta=float(d.mean()), lo=float(lo), hi=float(hi),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                episodes=len(d), scenes=len(scenes), bootstrap='paired scene-cluster percentile')


def subset(eps, scenes, sample=0):
    wanted = {(sample, s) for s in scenes}
    assert wanted <= eps.keys()
    return {k: eps[k] for k in sorted(wanted)}


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def analyze(out, groups, baseline, title):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Analysis is deterministic from pinned reports; re-writing generated tables is safe.
    rows = []
    for name, eps in groups.items():
        assert set(eps) == set(baseline)
        m = metrics(eps)
        m.update(method=name, compute_ratio=m['mean_agent_s'] / metrics(baseline)['mean_agent_s'])
        m.update(delta_published_policy=m['mean_peak_boxes'] - 1.27,
                 delta_published_planner=m['mean_peak_boxes'] - 1.41)
        rows.append(m)
    pairs = [dict(method=a, reference=b, **paired(groups[a], groups[b]))
             for a, b in itertools.permutations(groups, 2)]
    atomic_json(out / 'analysis.json', dict(title=title, metrics=rows, paired=pairs))
    table(out / 'metrics.csv', rows)
    table(out / 'paired.csv', pairs)
    lines = [f'# {title}', '', '| Method | Mean peak boxes | Success | Agent seconds | Ratio to A |',
             '|---|---:|---:|---:|---:|']
    lines += [f'| {r["method"]} | {r["mean_peak_boxes"]:.4f} | {r["success"]:.4f} | '
              f'{r["mean_agent_s"]:.3f} | {r["compute_ratio"]:.3f} |' for r in rows]
    lines += ['', 'Confidence intervals are descriptive, unadjusted for selection/multiple comparisons.',
              'Development results are not official 900-episode results.',
              'Published baseline differences are unpaired contextual comparisons.']
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric, label in [('mean_peak_boxes', 'Mean peak boxes'), ('success', 'Full-stack success'),
                          ('compute_ratio', 'Agent time / matched official planner')]:
        fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.15), 5))
        ax.bar([r['method'] for r in rows], [r[metric] for r in rows])
        ax.set_ylabel(label)
        ax.tick_params(axis='x', rotation=40)
        if metric == 'compute_ratio':
            ax.axhline(3, color='red', linestyle='--')
        fig.tight_layout()
        fig.savefig(out / (metric + '.png'), dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.15), 5))
    bottom = np.zeros(len(rows))
    for k in range(5):
        vals = np.array([r[f'peak_eq{k}'] for r in rows])
        ax.bar([r['method'] for r in rows], vals, bottom=bottom, label=str(k))
        bottom += vals
    ax.legend(title='Peak boxes')
    ax.tick_params(axis='x', rotation=40)
    fig.tight_layout()
    fig.savefig(out / 'stacking_distribution.png', dpi=160)
    plt.close(fig)
    return {r['method']: r for r in rows}


def convincing(a, b, dev, confirm):
    ds, cs = paired(dev[a], dev[b]), paired(confirm[a], confirm[b])
    both = paired({**dev[a], **confirm[a]}, {**dev[b], **confirm[b]})
    return (ds['delta'] > 0 and cs['delta'] > 0 and both['delta'] >= RULE['minimum_gain']
            and both['lo'] > 0), dict(development=ds, confirmation=cs, combined=both)


def select(dev, confirm, a_dev, a_confirm):
    combined = {k: {**dev[k], **confirm[k]} for k in CHOICES}
    eligible = []
    ratios = {}
    for k in CHOICES:
        ratios[k] = [metrics(g[k])['mean_agent_s'] / metrics(a)['mean_agent_s']
                     for g, a in [(dev, a_dev), (confirm, a_confirm),
                                  (combined, {**a_dev, **a_confirm})]]
        if all(r <= RULE['compute_limit'] for r in ratios[k]):
            eligible.append(k)
    if not eligible:
        raise RuntimeError('No eligible configuration meets 3x compute on both subsets')
    teacher_ok, teacher_evidence = convincing('sequential_teacher', 'sequential_released', dev, confirm)
    sequential_ok, sequential_evidence = convincing('sequential_released', 'original_released', dev, confirm)
    if 'sequential_released' in eligible and ('original_released' not in eligible or sequential_ok):
        chosen = 'sequential_released'
    elif 'original_released' in eligible:
        chosen = 'original_released'
    else:
        alternatives = [k for k in ('policy', 'sequential_released') if k in eligible]
        if not alternatives:
            if teacher_ok and 'sequential_teacher' in eligible:
                alternatives = ['sequential_teacher']
            else:
                raise RuntimeError('Only teacher is affordable, but evidence threshold fails')
        chosen = max(alternatives, key=lambda k: metrics(combined[k])['mean_peak_boxes'])
    if chosen == 'sequential_released' and teacher_ok and 'sequential_teacher' in eligible:
        chosen = 'sequential_teacher'
    policy_ok, policy_evidence = convincing(chosen, 'policy', dev, confirm)
    if 'policy' in eligible and chosen != 'policy' and not policy_ok:
        chosen = 'policy'
    return dict(chosen=chosen, eligible=eligible, ratios=ratios, teacher_evidence=teacher_evidence,
                sequential_evidence=sequential_evidence, versus_policy=policy_evidence, rule=RULE)

class Workflow:
    def __init__(self, out):
        self.out = Path(out).resolve()
        self.spec = definitions()
        self.code = commit(FINAL)
        self.scenes = R.official_scene_seeds(FINAL)
        self.uuid = physical_gpu()
        lock = read(PROJECT / 'runs/final_evaluation/timing_lock.json')
        assert lock['gpu_uuids'] == [self.uuid] and lock['workers'] == 10 and lock['gpu_count'] == 1
        self.pins = self.pin_inputs()
        pin_protocol(self.out / 'protocol.json', dict(rule=RULE, specs=self.spec, evaluator_commit=self.code,
                    orchestrator_commit=commit(REPO), gpu_uuid=self.uuid, workers=10, pins=self.pins))
        atomic_json(self.out / 'orchestration-revisions' / f'{uuid.uuid4().hex}.json',
                    dict(commit=commit(REPO), source_sha256=sha256(__file__),
                         recorded_at=datetime.now(timezone.utc).isoformat()))
        (self.out / 'SELECTION_RULE.md').write_text('# Frozen before confirmation\n\n' + json.dumps(RULE, indent=2) + '\n')

    def pin_inputs(self):
        import torch
        paths = {str(PROJECT / p): digest for p, digest in C.ARTIFACTS.values()}
        for path, expected in paths.items():
            assert Path(path).is_file() and sha256(path) == expected, f'Artifact hash mismatch: {path}'
        for name in ('teacher', 'self', 'scheduled-const50'):
            path = STUDY / 'equal-steps' / name / 'final.pt'
            payload = torch.load(path, map_location='cpu', weights_only=False)
            assert payload['info']['step'] == 5000, f'{path} is not step 5000'
            assert payload['info']['run']['precision'] == 'fp32' and payload['info']['run']['batch'] == 64
            info = checkpoint_check(path, self.spec['original_released']['model'])
            assert info['ok'] and info['loads_on_main'], f'Frozen tensors/loader incompatible: {path}'
            paths[str(path)] = sha256(path)
            del payload
        return paths

    def verify_pins(self):
        assert commit(FINAL) == self.code, 'Evaluator commit changed'
        for path, digest in self.pins.items():
            assert sha256(path) == digest, f'Pinned checkpoint/goals changed: {path}'
        if capture(['git', 'diff', '--name-only', 'HEAD'], FINAL):
            raise RuntimeError('Evaluator checkout has tracked modifications; stop for review')
        assert (FINAL / 'assets/sharpa').exists(), 'Missing simulator assets in integrated checkout'

    def sources(self, directory, spec, expected_scenes, sample):
        """Only official launch records establish reusable official hash/timing provenance."""
        valid = []
        timings = R.timing_sources(directory)
        for path, r in report_files(directory):
            if r['sample_seed'] != sample:
                continue
            validate(path, spec, expected_scenes, sample, self.code)
            source = timings.get(path.name)
            if source is None:
                source = recover_launch_source(directory, path, r)
                if source:
                    atomic_json(self.out / 'recovered-provenance' / directory.name / path.name, source)
            assert source and source['origin'] == 'launch', f'Missing launch provenance: {path}'
            assert list(source['gpu_uuids']) == [self.uuid] and source['gpu_count'] == 1 and source['workers'] == 10
            hashes = source['sha256']
            key = 'official_policy' if spec == self.spec['A'] else 's4a_policy'
            assert hashes.get(key) == self.pins[spec['policy']]
            assert hashes.get('world_model') == self.pins[spec['model']]
            if spec['kind'] != 'df':
                assert hashes.get('goals') == self.pins[str(PROJECT / C.ARTIFACTS['goals'][0])]
            valid.append(path)
        assert len(valid) <= 1, f'Duplicate official reports for seed {sample}: {directory}'
        return valid[0] if valid else None

    def official_reference(self, name, folder):
        eps, references = {}, []
        for sample in (0, 2, 3):
            path = self.sources(PROJECT / 'runs/final_evaluation' / folder,
                                self.spec[name], self.scenes, sample)
            assert path, f'Missing verified baseline {folder} seed {sample}; no new baseline runs are authorized'
            eps.update(validate(path, self.spec[name], self.scenes, sample, self.code))
            references.append(dict(path=str(path), sha256=sha256(path)))
        frozen_json(self.out / f'reference-{name}.json', references)
        return eps

    def history(self):
        groups, records = {}, []
        old_scenes = None
        for planner in ('original', 'sequential'):
            for model in ('released', 'scheduled-const50', 'self', 'teacher'):
                files = report_files(HISTORY / planner / model)
                assert len(files) == 1, f'Expected one finished historical report: {planner}/{model}'
                path, r = files[0]
                scenes = sorted(e['scene_seed'] for e in r['episodes'])
                assert scenes == self.scenes[:64], 'Historical scenes differ from first 64 official scenes'
                old_scenes = scenes
                spec = dict(self.spec['original_released'])
                spec['kind'] = 'goal' if planner == 'original' else 'sequential'
                if model != 'released':
                    spec['model'] = str(STUDY / 'equal-steps' / model / 'final.pt')
                # Existing direct evaluator reports did not record launch-time hashes/workers.
                # Validate current artifact identity and temporal consistency; do not invent old provenance.
                assert Path(spec['model']).stat().st_mtime <= path.stat().st_mtime
                key = planner + '_' + model
                groups[key] = validate(path, spec, scenes, 0, self.code)
                records.append(dict(path=str(path), report_sha256=sha256(path), model_sha256=self.pins[spec['model']],
                                    identity_basis='current pinned artifact at recorded path; checkpoint predates report; user-confirmed unchanged',
                                    timing_basis='user-supplied original command: GPU0 / workers10; no contemporaneous manifest'))
        frozen_json(self.out / 'historical-inputs.json', records)
        confirm = self.scenes[64:128]
        assert len(confirm) == 64 and not set(confirm) & set(old_scenes)
        frozen_json(self.out / 'scene-split.json', dict(development=old_scenes, confirmation=confirm,
                    official=self.scenes, confirmation_start_seed=confirm[0]))
        return groups, old_scenes, confirm

    def run(self, name, scenes, sample, stage):
        spec = self.spec[name]
        root = self.out / stage / name / f'seed-{sample}'
        root.mkdir(parents=True, exist_ok=True)
        signature = dict(spec=spec, scenes=scenes, sample_seed=sample, gpu_uuid=self.uuid, workers=10,
                         code=self.code, pins={p: self.pins[p] for p in
                         (spec['policy'], spec['model'], str(PROJECT / C.ARTIFACTS['goals'][0]))})
        frozen_json(root / 'expected.json', signature)
        receipt = root / 'complete.json'
        if receipt.exists():
            rec = read(receipt)
            assert sha256(rec['report']) == rec['sha256'], f'Completed report changed: {receipt}'
            log(f'Reuse completed {stage}/{name}/seed-{sample}')
            return validate(rec['report'], spec, scenes, sample, self.code), Path(rec['report'])
        # Recover a complete report written just before interruption. Failed/incomplete attempts stay intact.
        for attempt in sorted(root.glob('attempt-*')):
            meta = read(attempt / 'launch.json')
            if meta['signature'] != signature:
                raise RuntimeError('Attempt provenance differs')
            for path, r in report_files(attempt / 'results'):
                if meta.get('exit_code') not in (None, 0):
                    continue
                try:
                    eps = validate(path, spec, scenes, sample, self.code)
                except (AssertionError, KeyError, ValueError):
                    continue
                atomic_json(receipt, dict(report=str(path), sha256=sha256(path), recovered=True))
                return eps, path
        self.verify_pins()
        if shutil.disk_usage(self.out).free < 20 * 2**30:
            raise RuntimeError('Need at least 20 GiB free disk before launching')
        idle_guard()
        attempt = root / ('attempt-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:6])
        attempt.mkdir()
        cmd = [sys.executable, '-m', 'assignment.training.planning.evaluate', spec['policy'],
               '--world-model', spec['model'], '--kind', spec['kind'],
               '--split', 'val', '--start-seed', str(scenes[0]), '--scenes', str(len(scenes)),
               '--sample-seeds', str(sample), '--target-count', '4', '--horizon', '1795',
               '--configs', json.dumps(spec['config'], separators=(',', ':')),
               '--gpus', '0', '--workers', '10', '--out-dir', str(attempt / 'results')]
        if spec['kind'] != 'df':
            cmd += ['--goals', str(PROJECT / C.ARTIFACTS['goals'][0])]
        env = dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', OMP_NUM_THREADS='1')
        meta = dict(signature=signature, command=cmd, cwd=str(FINAL), started=datetime.now(timezone.utc).isoformat(),
                    status='running', python=sys.version, environment={k: env[k] for k in ('MUJOCO_GL','PYOPENGL_PLATFORM','OMP_NUM_THREADS')})
        atomic_json(attempt / 'launch.json', meta)
        (attempt / 'command.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd ' + shlex.quote(str(FINAL)) +
            '\nexport MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1\n' + shlex.join(cmd) + '\n')
        log(f'Start {stage}/{name}/seed-{sample}; {len(scenes)} scenes; log {attempt}/console.log')
        with (attempt / 'console.log').open('x') as stream:
            result = subprocess.run(cmd, cwd=FINAL, env=env, stdout=stream, stderr=subprocess.STDOUT)
        meta.update(exit_code=result.returncode, status='finished' if result.returncode == 0 else 'failed',
                    ended=datetime.now(timezone.utc).isoformat())
        atomic_json(attempt / 'launch.json', meta)
        if result.returncode:
            raise RuntimeError(f'Evaluation failed: {attempt}/console.log')
        files = report_files(attempt / 'results')
        assert len(files) == 1, f'Incomplete/duplicate evaluator output: {attempt}'
        path, _ = files[0]
        eps = validate(path, spec, scenes, sample, self.code)
        atomic_json(receipt, dict(report=str(path), sha256=sha256(path)))
        log(f'Completed {stage}/{name}/seed-{sample}: {metrics(eps)}')
        return eps, path

    def execute(self):
        self.verify_pins()
        log('Stage 1: validate and analyze existing eight runs and official baselines')
        official_a = self.official_reference('A', 'official_planner')
        official_b = self.official_reference('policy', 's4a_policy')
        old, dev_scenes, new_scenes = self.history()
        old['policy'] = subset(official_b, dev_scenes)
        old['A'] = subset(official_a, dev_scenes)
        analyze(self.out / 'analysis/development-eight', old, old['A'], 'Original eight-run development screen')
        log(f'Stage 2: confirmation on actual official IDs {new_scenes[0]}..{new_scenes[-1]} (64 scenes, no overlap)')
        dev = {n: old[n] for n in CHOICES}
        confirmation = {'policy': subset(official_b, new_scenes)}
        for name in CHOICES[:3]:
            confirmation[name], _ = self.run(name, new_scenes, 0, 'development-confirmation')
        log('Stage 3: separate and combined paired analyses')
        combined = {n: {**dev[n], **confirmation[n]} for n in CHOICES}
        for tag, groups, scenes in [('development', dev, dev_scenes),
                                    ('confirmation', confirmation, new_scenes),
                                    ('combined-128', combined, dev_scenes + new_scenes)]:
            base = subset(official_a, scenes)
            analyze(self.out / 'analysis' / tag, groups, base, tag)
        log('Stage 4: apply frozen numerical rule')
        decision = select(dev, confirmation, subset(official_a, dev_scenes), subset(official_a, new_scenes))
        name = decision['chosen']
        decision.update(spec=self.spec[name], checkpoint_sha256=self.pins[self.spec[name]['model']],
                        policy_sha256=self.pins[self.spec[name]['policy']], evaluator_commit=self.code,
                        teacher_step=5000, scenes=dev_scenes + new_scenes)
        frozen_json(self.out / 'selected.json', decision)
        (self.out / 'selection.md').write_text('# Final selection\n\nSelected: **' + name +
            '**\n\nThe fixed rule, paired evidence and exclusion ratios are in selected.json.\n\n' +
            json.dumps(decision, indent=2) + '\n')
        log(f'Selected {name}; model SHA256 {decision["checkpoint_sha256"]}')
        log('Stage 5: verified reuse or official 300 scenes x seeds 0,2,3, sequentially')
        winner, reports = {}, []
        folder = {'policy': 's4a_policy', 'original_released': 's4a_goal16',
                  'sequential_released': 's4a_sequential16'}.get(name)
        for sample in (0, 2, 3):
            reusable = self.sources(PROJECT / 'runs/final_evaluation' / folder, self.spec[name],
                                    self.scenes, sample) if folder else None
            if reusable:
                log(f'Reuse verified official {reusable}')
                eps = validate(reusable, self.spec[name], self.scenes, sample, self.code)
                path = reusable
            else:
                eps, path = self.run(name, self.scenes, sample, 'official')
            winner.update(eps)
            reports.append(dict(path=str(path), sha256=sha256(path)))
        frozen_json(self.out / 'official-results.json', reports)
        assert len(winner) == 900
        log('Stage 6: official summary, ablations, figures and reproduction records')
        final_groups = {'selected_' + name: winner, 'official_planner_A': official_a, 's4a_policy_B': official_b}
        final_rows = analyze(self.out / 'analysis/official-900', final_groups, official_a, 'Official 900 episodes')
        for sample in (0, 2, 3):
            groups = {n: {k: v for k, v in eps.items() if k[0] == sample} for n, eps in final_groups.items()}
            analyze(self.out / 'analysis' / f'official-seed-{sample}', groups, groups['official_planner_A'], f'Official seed {sample}')
        # Reuse C for a complete with/without-WM comparison if the winner is policy-only.
        c_files = [self.sources(PROJECT / 'runs/final_evaluation/s4a_goal16', self.spec['original_released'],
                               self.scenes, s) for s in (0, 2, 3)]
        if all(c_files):
            original = {}
            for s, p in zip((0, 2, 3), c_files):
                original.update(validate(p, self.spec['original_released'], self.scenes, s, self.code))
            exp_a = {'s4a_without_WM': official_b, 's4a_original_with_WM': original}
            if name != 'policy':
                exp_a['s4a_selected_with_WM'] = winner
            analyze(self.out / 'analysis/experiment-A', exp_a, official_a, 'Experiment A: same s4a, with versus without WM ranking')
        else:
            # Confirmation already contains matched with/without-WM data. No extra simulations are authorized.
            analyze(self.out / 'analysis/experiment-A-development', combined, subset(official_a, dev_scenes + new_scenes),
                    'Experiment A: development evidence only (complete official original-planner C unavailable)')
        analyze(self.out / 'analysis/experiment-B', old, old['A'],
                'Experiment B: matched development ablations; original/sequential x four world models')
        selected_ratio = final_rows['selected_' + name]['compute_ratio']
        status = 'PASS' if selected_ratio <= 3 else 'FAIL: selected model exceeds 3x on official results'
        commands = []
        for p in self.out.rglob('command.sh'):
            commands.append(p.read_text())
        (self.out / 'reproduce.sh').write_text('\n\n'.join(commands))
        (self.out / 'REPORT.md').write_text(
            '# Overnight experiment report\n\nSelected: **' + name + '**\n\nOfficial mean peak boxes: ' +
            f'{metrics(winner)["mean_peak_boxes"]:.6f}\n\nOfficial compute ratio: {selected_ratio:.4f} — {status}\n\n' +
            'See analysis/official-900 and official-seed-* for CSV/JSON/PNG/Markdown; analysis/experiment-A* and '
            'experiment-B for controlled comparisons. Development and official evidence are separate.\n\n'
            'selected.json freezes the checkpoint hash and inference configuration for future held-out evaluation. '
            'No future held-out command is guessed or executed.\n\n'
            'Historical development identities are retrospective, not launch-time cryptographic proof; '
            'historical timing relies on the supplied GPU0/workers10 command. New runs record both before launch. '
            'All official baseline reuse requires contemporaneous launch hashes and matching GPU UUID/workers.\n\n'
            'The combined 128 scenes include the original selection set and are not an independent final test. '
            'Official validation includes development scenes; it is not instructor-held-out evaluation.\n\n'
            'Intervals are scene-cluster bootstrap intervals; no multiplicity correction is claimed.\n\n'
            'Exact new commands: reproduce.sh. Existing official commands/provenance: paths in reference-*.json '
            'and their source launches/*/command.sh. Model identities: protocol.json.\n')
        atomic_json(self.out / 'finished.json', dict(selected=name, episodes=900, compute_ratio=selected_ratio,
                    compliant=selected_ratio <= 3, finished=datetime.now(timezone.utc).isoformat()))
        if selected_ratio > 3:
            raise RuntimeError(status + '; reports saved, no compliant submission claim')
        log(f'COMPLETE: {self.out}/REPORT.md')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Do not run with python -O: verification assertions must remain enabled')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.workflow.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This overnight workflow is already running; nothing launched')
        try:
            Workflow(args.out).execute()
        except BaseException as e:
            atomic_json(args.out / ('failure-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '.json'),
                        dict(error=str(e), type=type(e).__name__))
            log(f'STOPPED: {e}. Existing results preserved. See failure JSON and latest attempt log.')
            raise


if __name__ == '__main__':
    main()
