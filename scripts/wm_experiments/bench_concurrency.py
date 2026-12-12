"""Optional, manually run: how many world-model trainings should share one GPU, and where should the data live?

  concurrency  --root R --levels 1 2 3 4 --variants self teacher --seconds 90 --data-device gpu
      For each level N, N training processes are started, each loads its data and warms up, they all wait at a
      barrier, then run real optimizer steps (the trainer's own train_step on a throwaway model copy, nothing
      is saved into any study directory) for --seconds of wall clock at the same time. Reported per level:
      aggregate throughput in predictor windows/s (windows_per_step x steps, so mixed variants are comparable),
      per-process s/step, summed peak VRAM, and efficiency against N=1. The recommendation is the SMALLEST level
      within --tolerance of the best aggregate throughput that fits in memory: maximum utilisation is not assumed
      to minimise total time (more processes also contend for the CPU data path and slow every variant).

  verify-storage --root R
      Draws the same batches with the same generator from mmap and from GPU-resident storage and requires
      bit-identical tensors; also compares shard order and the select/test partition. Evidence for "storage
      does not change the sample distribution".

Neither action writes inside <root>/equal-steps, and neither touches checkpoints. Do not run them while a timed
closed-loop evaluation is using the GPU: both would be disturbed.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.wm_experiments import colab
from scripts.wm_experiments.suites import VARIANTS


def build_args(config, variant, data_device):
    from assignment.training.training import train_wm_strategies as T
    p = T.build_parser()
    args = p.parse_args([*VARIANTS[variant].argv(), *colab.common(dict(config, data_device=data_device)),
                         '--steps', str(config['extend_steps']), '--out', 'unused'])
    T.validate(p, args)
    return T, args


def worker(a):
    import torch
    from assignment.training.training import jepa
    from assignment.training.training.finetune_onpolicy import Train, freeze_for_training
    from assignment.training.training.jepa import load_model, with_noise_conditioning
    config = colab.read_config(a.root)
    T, args = build_args(config, a.variant, a.data_device)
    jepa.AMP_OVERRIDE = torch.float32                    # identical numerics policy to the study (fp32, no TF32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    model, _ = load_model(args.init, device)
    train = Train(args.data, device, args.data_device if args.data_device != 'gpu' else None)
    full = args.strategy == 'diffusion-full'
    if args.strategy.startswith('diffusion') and (not model.cfg.noise_cond or full and not model.cfg.noise_target):
        flat = train.ctx.to(device).float().flatten(0, 1)
        model = with_noise_conditioning(model, flat.mean(0).tolist(), flat.std(0).tolist(), args.df_pred_level,
                                        target=full, sample_steps=args.df_sample_steps)
    freeze_for_training(model)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    gens = tuple(torch.Generator(device).manual_seed(args.seed + 10**6 + i) for i in range(3))
    prob = T.scheduled_prob(args, args.steps // 2)
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(5):
        T.train_step(args, model, train, params, opt, gens, prob)
    torch.cuda.synchronize(device)
    sync = Path(a.sync_dir)
    (sync / f'ready-{a.index}').write_text('1')
    while not (sync / 'go').exists():
        time.sleep(0.05)
    steps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < a.seconds:
        T.train_step(args, model, train, params, opt, gens, prob)
        torch.cuda.synchronize(device)
        steps += 1
    elapsed = time.perf_counter() - t0
    (sync / f'result-{a.index}.json').write_text(json.dumps(dict(
        variant=a.variant, steps=steps, elapsed=elapsed, sec_per_step=elapsed / max(steps, 1),
        windows_per_step=T.compute_profile(args)['windows_per_step'],
        peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
        total_gib=torch.cuda.get_device_properties(device).total_memory / 2**30, data_device=a.data_device)))


def concurrency(a):
    root = Path(a.root)
    config = colab.read_config(root)
    colab.verify_inputs(root)
    out = root / 'bench-local' / f'concurrency-{a.data_device}-{colab.unique_name()}'
    out.mkdir(parents=True)
    hw = colab.hardware()
    results = []
    for level in a.levels:
        sync = out / f'level-{level}'
        sync.mkdir()
        procs = []
        for i in range(level):
            variant = a.variants[i % len(a.variants)]
            cmd = [sys.executable, '-m', 'scripts.wm_experiments.bench_concurrency', 'worker', '--root', str(root),
                   '--variant', variant, '--index', str(i), '--sync-dir', str(sync), '--seconds', str(a.seconds),
                   '--data-device', a.data_device]
            log = (sync / f'worker-{i}.log').open('w')
            procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
        deadline = time.time() + a.startup_timeout
        while len(list(sync.glob('ready-*'))) < level:
            if time.time() > deadline or any(p.poll() not in (None, 0) for p, _ in procs):
                for p, _ in procs:
                    p.kill()
                raise SystemExit(f'level {level}: a worker failed or timed out during startup; see {sync}/worker-*.log '
                                 '(out of memory is a valid finding: this level does not fit)')
            time.sleep(0.5)
        (sync / 'go').write_text('1')
        for p, log in procs:
            p.wait()
            log.close()
        rows = [json.loads(p.read_text()) for p in sorted(sync.glob('result-*.json'))]
        if len(rows) != level:
            raise SystemExit(f'level {level}: only {len(rows)} results; see {sync}')
        agg = sum(r['windows_per_step'] * r['steps'] / r['elapsed'] for r in rows)
        peak = sum(r['peak_reserved_gib'] for r in rows)
        results.append(dict(level=level, windows_per_s=agg, sec_per_step=[r['sec_per_step'] for r in rows],
                            sum_peak_reserved_gib=peak, total_gib=rows[0]['total_gib'], workers=rows))
        print(f'N={level}: {agg:,.0f} windows/s aggregate, s/step per process '
              f'{[round(r["sec_per_step"], 4) for r in rows]}, summed peak {peak:.1f}/{rows[0]["total_gib"]:.1f} GiB', flush=True)
    base = next((r['windows_per_s'] for r in results if r['level'] == 1), None)
    for r in results:
        r['speedup_vs_1'] = r['windows_per_s'] / base if base else None
    fits = [r for r in results if r['sum_peak_reserved_gib'] <= 0.9 * r['total_gib']]
    best = max((r['windows_per_s'] for r in fits), default=None)
    pick = next((r['level'] for r in sorted(fits, key=lambda x: x['level'])
                 if best and r['windows_per_s'] >= (1 - a.tolerance) * best), None)
    (out / 'bench-concurrency.json').write_text(json.dumps(
        dict(hardware=hw, config=config, data_device=a.data_device, variants=a.variants, seconds=a.seconds,
             measured=True, levels=results, recommended_jobs=pick, tolerance=a.tolerance), indent=1))
    print(f'\nSpeedup vs 1 process: ' + ', '.join(f'N={r["level"]}: {r["speedup_vs_1"]:.2f}x' for r in results if r['speedup_vs_1']))
    print(f'Recommended --jobs {pick} (smallest level within {a.tolerance:.0%} of the best that fits). '
          f'Report: {out / "bench-concurrency.json"}')


def verify_storage(a):
    import torch
    from assignment.training.training.finetune_onpolicy import Train
    from assignment.training.training.train_wm_strategies import prepare_val, scene_partition
    from assignment.training.training.finetune_onpolicy import load_shards
    config = colab.read_config(a.root)
    colab.verify_inputs(a.root)
    device = torch.device('cuda')
    mm, gp = Train(config['data'], device, 'mmap'), Train(config['data'], device, None)
    assert mm.files == gp.files, 'shard order differs'
    assert mm.n == gp.n and mm.k == gp.k
    g1, g2 = (torch.Generator(device).manual_seed(config['seed']) for _ in range(2))
    for i in range(a.batches):
        for x, y in zip(mm.sample(config['batch'], g1), gp.sample(config['batch'], g2)):
            assert torch.equal(x, y), f'batch {i} differs between mmap and gpu storage'
    v1, _ = load_shards(config['data'], 'val', mapped=True)
    v2, _ = load_shards(config['data'], 'val', mapped=False)
    p1, p2 = (scene_partition(v['seed'], config['test_fraction']) for v in (v1, v2))
    assert p1 == p2, 'select/test partition differs'
    print(json.dumps(dict(batches_identical=a.batches, train_states=mm.n, candidates=mm.k, shards=len(mm.files),
                          select_scenes=len(p1['select']), test_scenes=len(p1['test']), result='IDENTICAL')))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('concurrency')
    q.add_argument('--root', type=Path, default=Path('runs/wm-local'))
    q.add_argument('--levels', type=int, nargs='+', default=[1, 2, 3, 4])
    q.add_argument('--variants', nargs='+', default=['self'],
                   help='cycled over the processes of a level; e.g. self teacher scheduled-cosine')
    q.add_argument('--seconds', type=float, default=90.)
    q.add_argument('--data-device', choices=('gpu', 'cpu', 'mmap'), default='mmap')
    q.add_argument('--tolerance', type=float, default=0.05)
    q.add_argument('--startup-timeout', type=float, default=900.)
    q.set_defaults(fn=concurrency)
    q = sub.add_parser('worker')
    for flag in ('--root', '--variant', '--sync-dir', '--data-device'):
        q.add_argument(flag, required=True)
    q.add_argument('--index', type=int, required=True)
    q.add_argument('--seconds', type=float, required=True)
    q.set_defaults(fn=worker)
    q = sub.add_parser('verify-storage')
    q.add_argument('--root', type=Path, default=Path('runs/wm-local'))
    q.add_argument('--batches', type=int, default=200)
    q.set_defaults(fn=verify_storage)
    a = p.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()
