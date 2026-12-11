"""Optional worker-count throughput probe (run manually; NOT an official evaluation).

    python -m scripts.final_evaluation.bench_workers --gpus 0 --workers-list 8 10 12 14

For each worker count it runs the official evaluator on a short, unofficial job (the first
workers x --scenes-per-worker validation scenes, sample seed 0, --horizon 600 by default) into a
separate directory, while sampling GPU memory/utilization, available RAM and CPU load. It
reports, per worker count:
  * throughput: control steps per wall second (includes one model load per worker) and the
    steady-state rate workers x steps / episode-seconds (excludes it);
  * agent seconds per 1000 steps and its inflation relative to the smallest count (GPU contention,
    which raises agent_s for every configuration timed at that count);
  * measured RAM and VRAM per worker, and the largest count the machine's RAM would allow;
  * a projected upper bound for one 900-episode official configuration.
It recommends the fewest workers within 5% of the best throughput. Scores from this probe mean
nothing. Results go to <data-root>/runs/final_evaluation_bench/, never to the official results.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time

from . import configs as C
from . import hardware as H
from .launch import REPO, artifact_paths, child_env, default_data_root, default_gpus, utc_now
from .reports import load_reports


class Monitor(threading.Thread):
    def __init__(self, gpu_ids, interval):
        super().__init__(daemon=True)
        self.gpu_ids, self.interval, self.stop = set(gpu_ids), interval, threading.Event()
        self.gpu_mem, self.gpu_util, self.ram_avail, self.cpu_busy = [], [], [], []

    def _cpu(self):
        f = [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
        return sum(f), f[3] + f[4]

    def run(self):
        exe = shutil.which('nvidia-smi')
        last = self._cpu()
        while not self.stop.wait(self.interval):
            if exe:
                out = subprocess.run([exe, '--query-gpu=index,memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
                mem = util = 0.
                for line in out.strip().splitlines():
                    f = [x.strip() for x in line.split(',')]
                    if f[0].isdigit() and int(f[0]) in self.gpu_ids:
                        mem += float(f[1]) / 1024
                        util = max(util, float(f[2]) if f[2].replace('.', '', 1).isdigit() else 0.)
                self.gpu_mem.append(mem)
                self.gpu_util.append(util)
            self.ram_avail.append(H.memory_info()['available_gib'])
            now = self._cpu()
            total, idle = now[0] - last[0], now[1] - last[1]
            self.cpu_busy.append(100 * (1 - idle / total) if total else 0.)
            last = now


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default='s4a_goal16', choices=list(C.BY_NAME))
    p.add_argument('--workers-list', type=int, nargs='+', default=[8, 10, 12, 14])
    p.add_argument('--scenes-per-worker', type=int, default=2)
    p.add_argument('--horizon', type=int, default=600, help='control steps per probe episode (official: 1795)')
    p.add_argument('--gpus', default=default_gpus())
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--interval', type=float, default=2.0, help='monitor sampling period (s)')
    p.add_argument('--data-root', default=str(default_data_root()))
    p.add_argument('--out', default=None, help='default: <data-root>/runs/final_evaluation_bench/<UTC time>')
    p.add_argument('--official-policy')
    p.add_argument('--s4a-policy')
    p.add_argument('--world-model')
    p.add_argument('--goals')
    p.add_argument('--dry-run', action='store_true', help='print the probe commands only')
    args = p.parse_args()
    cfg = C.BY_NAME[args.config]
    paths = artifact_paths(args)
    gpu_ids = [int(g) for g in args.gpus.split(',')]
    out = Path(args.out or Path(args.data_root) / 'runs/final_evaluation_bench' / utc_now().strftime('%Y%m%dT%H%M%SZ'))
    for key in {cfg.policy, 'world_model'} | ({'goals'} if cfg.uses_goals else set()):
        if not paths[key].is_file():
            raise SystemExit(f'missing {key}: {paths[key]}')
    snap = H.snapshot()
    print(H.describe(snap))
    print(f'PROBE ONLY (horizon {args.horizon}, sample seed 0): not an official result. Output: {out}')
    results = []
    for w in args.workers_list:
        run_dir = out / f'workers{w}'
        cmd = [args.python, '-m', 'assignment.training.planning.evaluate', str(paths[cfg.policy]),
               '--world-model', str(paths['world_model'])]
        if cfg.uses_goals:
            cmd += ['--kind', cfg.kind, '--goals', str(paths['goals'])]
        cmd += ['--scenes', str(w * args.scenes_per_worker), '--sample-seeds', '0', '--target-count', '4',
                '--horizon', str(args.horizon), '--configs', cfg.configs_json(), '--gpus', args.gpus,
                '--workers', str(w), '--out-dir', str(run_dir)]
        print(f'\n--- {w} workers\n{shlex.join(cmd)}')
        if args.dry_run:
            continue
        run_dir.mkdir(parents=True, exist_ok=False)
        base = H.snapshot()
        mem0 = sum(g['memory_used_gib'] or 0 for g in base['gpus'] if g['index'] in gpu_ids)
        ram0 = base['memory']['available_gib']
        mon = Monitor(gpu_ids, args.interval)
        mon.start()
        t0 = time.time()
        with open(run_dir / 'stdout.log', 'w') as so, open(run_dir / 'stderr.log', 'w') as se:
            code = subprocess.run(cmd, cwd=REPO, env=child_env(), stdout=so, stderr=se).returncode
        elapsed = time.time() - t0
        mon.stop.set()
        mon.join()
        reps = [r for _, r in load_reports(run_dir)]
        row = dict(workers=w, exit_code=code, elapsed_s=round(elapsed, 1))
        if code == 0 and reps:
            eps = reps[0]['episodes']
            steps = sum(e['steps'] for e in eps)
            wall = reps[0]['wall_s']
            row.update(episodes=len(eps), control_steps_per_s=steps / wall,
                       steady_state_steps_per_s=w * steps / sum(e['seconds'] for e in eps),
                       agent_s_per_1000_steps=1000 * sum(e['agent_s'] for e in eps) / steps,
                       sim_s_per_1000_steps=1000 * sum(e['seconds'] - e['agent_s'] for e in eps) / steps,
                       vram_per_worker_gib=(max(mon.gpu_mem) - mem0) / w if mon.gpu_mem else None,
                       ram_per_worker_gib=(ram0 - min(mon.ram_avail)) / w if mon.ram_avail and ram0 else None,
                       mean_gpu_util=statistics.fmean(mon.gpu_util) if mon.gpu_util else None,
                       mean_cpu_busy=statistics.fmean(mon.cpu_busy) if mon.cpu_busy else None,
                       min_ram_available_gib=min(mon.ram_avail) if mon.ram_avail else None)
            # Upper bound: every official episode runs the full horizon (successes end earlier).
            row['projected_900_episode_hours'] = 900 * C.OFFICIAL_HORIZON / row['control_steps_per_s'] / 3600
        else:
            row['error'] = f'exit {code}; see {run_dir}/stderr.log (out of memory?)'
        results.append(row)
        print(json.dumps(row, indent=1))
        if code != 0:
            print('Stopping: larger worker counts would fail the same way.')
            break
    if args.dry_run or not results:
        return
    ok = [r for r in results if 'control_steps_per_s' in r]
    if ok:
        ref = min(ok, key=lambda r: r['workers'])
        total_gib = snap['memory']['total_gib'] or 0
        print(f"\n{'workers':>7} {'steps/s':>8} {'steady':>8} {'agent s/1k':>10} {'contention':>10} "
              f"{'RAM/w GiB':>9} {'VRAM/w GiB':>10} {'GPU %':>6} {'CPU %':>6} {'900-ep h':>8}")
        for r in ok:
            r['agent_inflation_vs_fewest'] = r['agent_s_per_1000_steps'] / ref['agent_s_per_1000_steps']
            if r.get('ram_per_worker_gib'):
                r['max_workers_by_ram'] = int((total_gib - H.RAM_RESERVE_GIB) // r['ram_per_worker_gib'])
            print(f"{r['workers']:>7} {r['control_steps_per_s']:>8.0f} {r['steady_state_steps_per_s']:>8.0f} "
                  f"{r['agent_s_per_1000_steps']:>10.1f} {r['agent_inflation_vs_fewest']:>9.2f}x "
                  f"{(r.get('ram_per_worker_gib') or 0):>9.2f} {(r.get('vram_per_worker_gib') or 0):>10.2f} "
                  f"{(r.get('mean_gpu_util') or 0):>6.0f} {(r.get('mean_cpu_busy') or 0):>6.0f} "
                  f"{r['projected_900_episode_hours']:>8.1f}")
        best = max(r['control_steps_per_s'] for r in ok)
        pick = min((r for r in ok if r['control_steps_per_s'] >= .95 * best), key=lambda r: r['workers'])
        summary = dict(config=cfg.name, gpus=args.gpus, horizon=args.horizon, results=results,
                       recommended_workers=pick['workers'],
                       rule='fewest workers within 5% of the best measured throughput (less GPU contention in agent_s)',
                       hardware=snap)
        (out / 'bench_summary.json').write_text(json.dumps(summary, indent=2, default=str))
        print(f"\nRecommended --workers {pick['workers']} for {cfg.name} on GPUs {args.gpus} "
              f"(throughput {pick['control_steps_per_s']:.0f} control steps/s, best {best:.0f}). "
              f"Projected 900-episode run: <= {pick['projected_900_episode_hours']:.1f} h. Summary: {out}/bench_summary.json")
        print('Measured per-worker memory can be passed to launch.py via --ram-per-worker / --vram-per-worker.')


if __name__ == '__main__':
    main()
