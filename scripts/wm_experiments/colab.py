"""Manual, sequential Colab batches. No daemon, scheduler, or GPU availability watcher.

Every public operation is called only by a notebook gate or an explicit CLI command.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid
import zipfile

from assignment.training.training.durable_checkpoint import (
    atomic_json, atomic_write, atomic_torch, load_generation, sha256,
)
from scripts.wm_experiments.suites import VARIANTS

TRAIN = 'assignment.training.training.train_wm_strategies'
EVAL = 'assignment.training.training.evaluate_wm_strategies'
FIGURES = 'assignment.training.training.visualize_wm_strategies'
BATCHES = {
    '1': ['self', 'teacher', 'scheduled-cosine', 'diffusion'],
    '2': ['self-combined-1', 'self-hlinear', 'self-rank'],
    '3': ['scheduled-const50', 'scheduled-sigmoid', 'diffusion-full'],
    '4': ['self-hfinal', 'teacher-hlinear', 'self-combined-0.1',
          'self-combined-pairwise', 'teacher-combined-1'],
}
DEFAULT = dict(batch=64, seed=0, lr=1e-4, warmup=250, horizon=16,
               precision='fp32', data_device='mmap', screen_steps=1000,
               extend_steps=5000, test_fraction=0.5, eval_every=250,
               save_every=50, log_every=25, eval_chunk=16,
               data='dataset/onpolicy-smwm-c3',
               init='checkpoints/jepa/smwm-c3/model.pt',
               goals='dataset/goals/scripted-val300-every80/goals.npz')


def unique_name():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]


def hardware():
    import torch
    return dict(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version())


def command(args, log=None):
    """Foreground child only. Errors stop this batch; no next batch is invoked."""
    cmd = [sys.executable, '-m', *map(str, args)]
    print(' '.join(cmd), flush=True)
    if log is None:
        subprocess.run(cmd, check=True)
    else:
        with Path(log).open('x') as out:
            subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)


def read_config(root):
    return json.loads((Path(root) / 'study.json').read_text())


def configure(root, config):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if set(config) != set(DEFAULT):
        raise ValueError('study settings must contain exactly DEFAULT keys')
    if config['precision'] != 'fp32':
        raise ValueError('This portable Colab study requires explicit fp32')
    for key in ('batch', 'warmup', 'screen_steps', 'extend_steps', 'eval_every', 'save_every', 'log_every', 'eval_chunk'):
        if config[key] < 1:
            raise ValueError(f'{key} must be positive')
    if config['screen_steps'] > config['extend_steps']:
        raise ValueError('screen_steps must not exceed extend_steps')
    for key in ('data', 'init', 'goals'):
        if config[key] != DEFAULT[key]:
            raise ValueError('Use the original repository-relative input paths for portable recovery')
    path = root / 'study.json'
    if path.exists() and read_config(root) != config:
        raise ValueError('Existing study settings differ. Restore them or choose a NEW study root.')
    if not path.exists():
        atomic_json(path, config)
    return config


def common(config):
    pairs = {'data': config['data'], 'init': config['init'], 'goals': config['goals'],
             'batch': config['batch'], 'seed': config['seed'], 'lr': config['lr'],
             'warmup': config['warmup'], 'horizon': config['horizon'],
             'precision': config['precision'], 'data-device': config['data_device'],
             'test-fraction': config['test_fraction'], 'eval-chunk': config['eval_chunk']}
    return [v for key, value in pairs.items() for v in ('--' + key, str(value))]


def verify_inputs(root):
    manifest = json.loads((Path(root) / 'inputs.json').read_text())
    for item in manifest['files']:
        path = Path(item['local'])
        if not path.is_file() or sha256(path) != item['sha256']:
            raise ValueError(f'Missing/changed input: {path}; rerun the download/verification cell')
    expected = {str(Path(item['local'])) for item in manifest['files']
                if item['remote'].startswith('onpolicy-smwm-c3/')}
    actual = {str(p) for split in ('train', 'val')
              for p in Path(DEFAULT['data']).glob(f'{split}-r*.npz')}
    if actual != expected:
        raise ValueError('Unexpected or missing shards; use the exact pinned input set')
    return manifest


def download(root):
    """Only allowed on-policy shards, validation goals, and released model; pinned HF commits."""
    from huggingface_hub import HfApi, hf_hub_download
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'inputs.json'
    if path.exists():
        manifest = json.loads(path.read_text())
    else:
        api = HfApi()
        datasets = 'YongYong/cis6280-stack-datasets-v2'
        models = 'YongYong/cis6280-stack-world-models-v2'
        ds = api.repo_info(datasets, repo_type='dataset', files_metadata=True)
        wm = api.repo_info(models, repo_type='model', files_metadata=True)
        files = []
        for repo, kind, info, dest in ((datasets, 'dataset', ds, 'dataset'),
                                        (models, 'model', wm, 'checkpoints')):
            for item in info.siblings:
                name = item.rfilename
                allowed = (kind == 'dataset' and (
                    (name.startswith(('onpolicy-smwm-c3/train-r', 'onpolicy-smwm-c3/val-r'))
                     and name.endswith('.npz')) or name == 'goals/scripted-val300-every80/goals.npz'))
                allowed |= kind == 'model' and name == 'jepa/smwm-c3/model.pt'
                if allowed:
                    lfs = item.lfs
                    digest = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
                    if not digest:
                        raise ValueError(f'Missing upstream LFS SHA256 for {name}; refusing unverified artifact')
                    files.append(dict(repo=repo, repo_type=kind, revision=info.sha, remote=name,
                                      local=str(Path(dest) / name), sha256=digest, bytes=item.size))
        names = [f['remote'] for f in files]
        required = ['jepa/smwm-c3/model.pt', 'goals/scripted-val300-every80/goals.npz']
        if not all(n in names for n in required) or not all(
                any(n.startswith('onpolicy-smwm-c3/' + split + '-r') for n in names) for split in ('train', 'val')):
            raise ValueError('Required release files absent from upstream metadata')
        # Cross-check the abbreviated release identities recorded in this branch's README.
        for item in files:
            if item['remote'] == required[0] and not (
                    item['sha256'].startswith('26590118') and item['sha256'].endswith('21aa')):
                raise ValueError('Released model identity changed; investigate before starting a new study')
            if item['remote'] == required[1] and not (
                    item['sha256'].startswith('806baf20') and item['sha256'].endswith('a965')):
                raise ValueError('Validation goals identity changed; investigate before starting a new study')
        manifest = dict(files=files)
        atomic_json(path, manifest)  # pins are persistent even if interrupted during download
    missing_bytes = sum(item['bytes'] for item in manifest['files'] if not Path(item['local']).exists())
    if shutil.disk_usage('.').free < missing_bytes + 2**30:
        raise OSError('Insufficient local disk for compressed downloads plus 1 GiB headroom')
    for item in manifest['files']:
        dest = Path(item['local'])
        if dest.exists():
            if sha256(dest) != item['sha256']:
                raise ValueError(f'{dest} has a wrong hash; move it aside manually before retrying')
            continue
        hf_hub_download(item['repo'], item['remote'], repo_type=item['repo_type'],
                        revision=item['revision'], local_dir=dest.parts[0])
        if sha256(dest) != item['sha256']:
            raise ValueError(f'SHA256 failed: {dest}')
    verify_inputs(root)
    print(f'Verified {len(manifest["files"])} files; no raw data, simulator assets, or policy checkpoints.')


def inventory(config):
    """NPY headers only; no full-array loads or GPU allocations."""
    from assignment.training.training.mapped_shards import inspect_shards, KEYS
    import psutil
    result = dict(ram_available_gib=psutil.virtual_memory().available / 2**30,
                  disk_free_gib=shutil.disk_usage('.').free / 2**30)
    for split in ('train', 'val'):
        files, desc = inspect_shards(config['data'], split)
        size = sum(d[k]['bytes'] for d in desc for k in KEYS)
        result[split] = dict(shards=len(files), states=sum(d['seed']['shape'][0] for d in desc),
                             uncompressed_gib=size / 2**30,
                             largest_member_gib=max(d[k]['bytes'] for d in desc for k in KEYS) / 2**30)
    with zipfile.ZipFile(config['goals']) as archive:
        result['goal_frames_gib'] = archive.getinfo('sub_frames.npy').file_size / 2**30
    print(json.dumps(result, indent=2))
    print('CPU concatenation can transiently need 2–3x uncompressed data; GPU storage also needs model, '
          'optimizer and activations. mmap is the conservative default; it needs uncompressed disk space '
          'plus one largest member, while the OS can evict mapped pages.')
    return result


def storage_config(config, data_device):
    """Run-time storage override. Where the train shards live does not change the batch sequence (indices
    are drawn on the compute device) and is not part of the resume check (RUN_KEYS), so it is applied only
    to the child command line and never to study.json / launch.json, which stay as the recovered study."""
    if data_device is None:
        return config
    if data_device not in ('gpu', 'cpu', 'mmap'):
        raise ValueError('data_device must be gpu, cpu or mmap')
    return dict(config, data_device=data_device)


def run_variants(root, names, phase='screen', budget='steps', bench=None, data_device=None):
    root = Path(root)
    config = read_config(root)
    train_config = storage_config(config, data_device)
    if phase not in ('screen', 'extend') or budget not in ('steps', 'compute'):
        raise ValueError('Invalid phase/budget')
    if not names or any(n not in VARIANTS for n in names):
        raise ValueError('Choose known variants explicitly')
    if phase == 'extend':
        names = list(dict.fromkeys(['self', *names]))
    verify_inputs(root)
    machine = hardware()
    points = None
    if budget == 'compute':
        if bench is None:
            raise ValueError('Equal compute requires an explicit benchmark JSON')
        measured = json.loads(Path(bench).read_text())
        if measured['hardware'] != machine or measured['config'] != config:
            raise ValueError('Equal-compute benchmark must match this hardware, software and study configuration')
        points = measured['points']
    for name in names:
        if phase == 'extend' and not (root / 'equal-steps' / name / 'screen.pt').exists() and budget == 'steps':
            raise ValueError(f'{name} must complete its screen before extension')
        total, target = config['extend_steps'], config['screen_steps']
        if points is not None:
            ref = points[f'self@{config["batch"]}']['sec_per_step']
            sec = points[f'{name}@{config["batch"]}']['sec_per_step']
            total = max(1, math.floor(config['extend_steps'] * ref / sec))
            target = min(total, max(1, math.floor(config['screen_steps'] * ref / sec)))
        if phase == 'extend':
            target = total
        sub = 'equal-steps' if budget == 'steps' else 'equal-compute-' + machine['gpu'].replace(' ', '-')
        out = root / sub / name
        out.mkdir(parents=True, exist_ok=True)
        launch = dict(variant=name, config=config, steps=total, budget=budget,
                      benchmark_sha256=sha256(bench) if bench is not None and points is not None else None,
                      hardware=machine if points is not None else None)
        launch_path = out / 'launch.json'
        if launch_path.exists() and json.loads(launch_path.read_text()) != launch:
            raise ValueError(f'Run configuration differs: {out}; do not overwrite it')
        state = load_generation(out)
        endpoint = out / ('screen.pt' if phase == 'screen' else 'final.pt')
        if endpoint.exists() and (state is None or state['step'] < target):
            raise ValueError(f'{endpoint} is ahead of recovery state. Preserve this result and restore a '
                             'matching recovery generation/export before resuming; it will not be overwritten.')
        if phase == 'extend' and state is None:
            raise ValueError(f'{name} has no screening checkpoint; screen it first')
        if state is not None and state['step'] >= target:
            endpoint = out / ('screen.pt' if phase == 'screen' else 'final.pt')
            if not endpoint.exists():
                # A disconnect may occur after the state commit but before endpoint publication.
                if phase == 'screen' and state['step'] != target:
                    raise ValueError(f'Missing historical screen checkpoint: {out}')
                payload = state['latest.pt']
                atomic_torch(endpoint, payload)
            print(f'Skip completed {name}: {state["step"]} steps')
            continue
        if not launch_path.exists():
            atomic_json(launch_path, launch)
        invocation = unique_name()
        atomic_json(out / f'invocation-{invocation}.json', dict(
            hardware=machine, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            argv=common(train_config), phase=phase, target=target, resumed_from=state['step'] if state else 0))
        del state
        args = [TRAIN, *VARIANTS[name].argv(), *common(train_config), '--steps', str(total),
                '--stop-at', str(target), '--out', str(out), '--durable', '--resume',
                '--eval-every', str(config['eval_every']), '--save-every', str(config['save_every']),
                '--log-every', str(config['log_every'])]
        command(args, out / f'console-{invocation}.log')
        state = load_generation(out)
        if state is None or state['step'] < target:
            raise RuntimeError(f'{name} did not commit its target step')
        if phase == 'screen' and not (out / 'screen.pt').exists():
            atomic_torch(out / 'screen.pt', state['latest.pt'])
        del state
        print(f'Completed {name} at step {target}', flush=True)
    status(root)
    print('Assigned batch finished. No other batch will launch.')


def status(root):
    rows = []
    for run in sorted(Path(root).glob('equal-*/*')):
        if not run.is_dir():
            continue
        state = load_generation(run)
        if state is None:
            continue
        rows.append(dict(variant=run.name, group=run.parent.name, steps=state['step'],
                         train_minutes=round(state.get('train_s', 0.) / 60, 2),
                         selection=state.get('selection_metrics')))
        del state
    columns = ('h1', 'h4', 'h16', 'mean', 'agree', 'pairwise', 'regret')
    print('group variant steps select_step train_minutes ' + ' '.join(columns))
    for row in rows:
        metrics = row['selection'] or {}
        print(row['group'], row['variant'], row['steps'], metrics.get('step', '-'), row['train_minutes'],
              *[f'{metrics[k]:.4f}' if k in metrics else '-' for k in columns])
    return rows


def benchmark(root, names, batches=(64, 128, 256), steps=5):
    root = Path(root)
    config = read_config(root)
    verify_inputs(root)
    out = root / 'bench' / unique_name()
    out.mkdir(parents=True)
    result = dict(hardware=hardware(), config=config, points={})
    for name in names:
        for batch in batches:
            point_config = dict(config, batch=batch)
            cmd = [sys.executable, '-m', TRAIN, *VARIANTS[name].argv(), *common(point_config),
                   '--out', str(out / 'scratch'), '--calibrate-only', '--calibrate-steps', str(steps),
                   '--steps', str(config['extend_steps'])]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            (out / f'{name}-{batch}.log').write_text(proc.stdout + proc.stderr)
            rows = []
            for line in proc.stdout.splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            point = rows[-1] if proc.returncode == 0 and rows else dict(
                error=f'exit {proc.returncode}; see log', oom='out of memory' in proc.stderr.lower())
            result['points'][f'{name}@{batch}'] = point
            atomic_json(out / 'bench.json', result)
            print(name, batch, point)
    fits = [b for b in batches if all(
        'sec_per_step' in result['points'][f'{n}@{b}'] and
        result['points'][f'{n}@{b}']['peak_reserved_gib'] <=
        0.8 * result['points'][f'{n}@{b}']['total_gib'] for n in names)]
    print('Conservative common batch:', min(fits) if fits else 'none; inspect failures')
    for name in names:
        point = result['points'].get(f'{name}@{config["batch"]}', {})
        if 'sec_per_step' in point:
            sec = point['sec_per_step']
            print(f'{name}: screen ~{1000 * sec / 60:.1f} min; extension ~{4000 * sec / 60:.1f} min '
                  '(training only; add evaluation, I/O, downloads, interruptions)')
    print('Benchmark:', out / 'bench.json')
    return out / 'bench.json'


def smoke(root):
    """Two real training steps in an isolated directory, then one resume step."""
    root = Path(root)
    config = read_config(root)
    verify_inputs(root)
    out = root / 'smoke' / unique_name()
    for stop in (1, 2):
        command([TRAIN, *VARIANTS['self'].argv(), *common(config), '--out', out,
                 '--steps', str(config['extend_steps']), '--stop-at', str(stop),
                 '--durable', '--resume', '--eval-every', '1', '--save-every', '1'])
    from scripts.wm_experiments.closed_loop import check
    result = check(out / 'latest.pt', config['init'])
    if not result['ok']:
        raise RuntimeError(result)
    print(result)


def evaluate(root, split='select', which='screen', names=None, figures=True, group='equal-steps', data_device=None):
    root = Path(root)
    config = storage_config(read_config(root), data_device)
    if split not in ('select', 'test') or which not in ('screen', 'final', 'selected'):
        raise ValueError('Invalid split/checkpoint')
    if split == 'test' and names is None:
        raise ValueError('Freeze an explicit final variant list before opening the reserved test split')
    verify_inputs(root)
    if not group.startswith('equal-') or Path(group).name != group:
        raise ValueError('Invalid result group')
    filename = {'screen': 'screen.pt', 'final': 'final.pt', 'selected': 'model.pt'}[which]
    models = [('released', Path(config['init']))]
    requested = list(dict.fromkeys(['self', *(names if names is not None else VARIANTS)]))
    for name in requested:
        if name not in VARIANTS:
            raise ValueError(name)
        run = root / group / name
        endpoint = run / ('screen.pt' if which == 'screen' else 'final.pt')
        path = run / filename
        if endpoint.exists() and path.exists():
            models.append((name, path))
        else:
            print(f'Skip incomplete {name}')
    if len(models) == 1:
        raise ValueError('No completed variants to compare')
    out = root / 'reports' / f'{group}-{which}-{split}-{unique_name()}'
    out.mkdir(parents=True)
    atomic_json(out / 'inputs.json', dict(split=split, which=which, config=config,
        models=[dict(name=n, path=str(p), sha256=sha256(p)) for n, p in models]))
    shared = ['--data', config['data'], '--goals', config['goals'], '--split', split,
              '--test-fraction', str(config['test_fraction']), '--precision', config['precision'],
              '--eval-chunk', str(config['eval_chunk'])]
    if config['data_device'] == 'mmap':
        shared += ['--mmap-data']
    specs = [v for n, p in models for v in ('--model', f'{n}={p}')]
    command([EVAL, *shared, *specs, '--out', out / 'metrics.json'])
    report = json.loads((out / 'metrics.json').read_text())
    columns = ['h1', 'h4', 'h16', 'mean', 'agree', 'pairwise', 'regret']
    with (out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', *columns, *[f'h{i}' for i in range(1, config['horizon'] + 1)]])
        for name, row in report['results'].items():
            writer.writerow([name, *[row[c] for c in columns], *row['per_step']])
    if figures:
        # Each panel has released + up to seven variants; every completed variant is included.
        for i in range(1, len(models), 7):
            group = [models[0], *models[i:i + 7]]
            group_specs = [v for n, p in group for v in ('--model', f'{n}={p}')]
            command([FIGURES, *shared, *group_specs, '--out', out / f'figures-{i:02d}'])
    print('Fresh report:', out)
    return out


def export(root):
    root = Path(root).resolve()
    # No training runs concurrently in this workflow. Snapshot only after a foreground cell stops.
    target = root.parent / f'{root.name}-{unique_name()}.zip'
    files = [p for p in root.rglob('*') if p.is_file() and not p.name.endswith('.tmp')]
    manifest = {str(p.relative_to(root)): sha256(p) for p in files}
    def write(stream):
        with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for path in files:
                archive.write(path, str(Path('study') / path.relative_to(root)))
            archive.writestr('export-manifest.json', json.dumps(manifest, indent=2))
    atomic_write(target, write)
    atomic_json(target.with_suffix('.zip.sha256.json'), dict(file=target.name, sha256=sha256(target)))
    print(target)
    return target


def import_archive(archive, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Import into a new directory; never merge over existing results')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = (destination / name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive member')
        z.extractall(destination)
    manifest = json.loads((destination / 'export-manifest.json').read_text())
    for name, digest in manifest.items():
        if sha256(destination / 'study' / name) != digest:
            raise ValueError(f'Export hash mismatch: {name}')
    print(destination / 'study')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('download', 'status', 'run', 'evaluate', 'bench', 'smoke', 'export', 'import'))
    p.add_argument('--root', type=Path, default=Path('runs/wm-colab'))
    p.add_argument('--batch-id', choices=tuple(BATCHES))
    p.add_argument('--variants', nargs='+')
    p.add_argument('--phase', choices=('screen', 'extend'), default='screen')
    p.add_argument('--budget', choices=('steps', 'compute'), default='steps')
    p.add_argument('--benchmark', type=Path)
    p.add_argument('--split', choices=('select', 'test'), default='select')
    p.add_argument('--which', choices=('screen', 'final', 'selected'), default='screen')
    p.add_argument('--archive', type=Path)
    p.add_argument('--group', default='equal-steps')
    p.add_argument('--data-device', choices=('gpu', 'cpu', 'mmap'), default=None,
                   help='Override where train/val shards live for this invocation only (default: study.json)')
    a = p.parse_args()
    if a.action == 'run':
        names = BATCHES[a.batch_id] if a.batch_id else a.variants
        if not names:
            p.error('run needs --batch-id or --variants')
        run_variants(a.root, names, a.phase, a.budget, a.benchmark, a.data_device)
    elif a.action == 'evaluate':
        evaluate(a.root, a.split, a.which, a.variants, group=a.group, data_device=a.data_device)
    elif a.action == 'bench':
        benchmark(a.root, a.variants or ['self', 'teacher', 'self-combined-1', 'diffusion', 'diffusion-full'])
    elif a.action == 'import':
        if a.archive is None:
            p.error('import needs --archive')
        import_archive(a.archive, a.root)
    else:
        globals()[a.action](a.root)


if __name__ == '__main__':
    main()
