"""Hardware detection and worker-count recommendation for the official evaluator.

How the evaluator uses hardware (assignment/training/planning/evaluate.py):
  * A spawn-context ProcessPoolExecutor with --workers processes. Worker i is pinned to
    GPU gpus[i % len(gpus)] through CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID, and renders
    headless with MUJOCO_GL=egl. torch uses 1 CPU thread per worker.
  * Each worker loads its own copy of the policy and world model (no batching across workers)
    and, for goal planners, the whole goals.npz into RAM.
  * MuJoCo physics runs on the worker's CPU core for all 1795 steps; the agent runs on the GPU
    once every 5 steps. In the s4a screen (RTX 5090, 8 workers) policy-only episodes spent
    25 of 183 s in the agent and goal16 episodes 98 of 248 s, so the simulator is the main
    per-worker cost, and GPU contention grows with the number of planner workers.

So the limits are: one physical core per worker, RAM per worker, VRAM per worker and,
for planners, GPU compute. The per-worker costs below are estimates, not measurements; use
bench_workers.py to measure them, then pass --workers explicitly.
"""
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess

GIB = 1024**3

# Per-worker cost (GiB). VRAM: Sarah's candidate-budget runs on this RTX 5090 recorded a peak torch
# reservation of 0.40 GiB per worker for the official planner with 16 and 32 candidates; add
# ~0.5-0.7 GiB for the CUDA context and the EGL context. RAM is an estimate (Python + torch + CUDA
# runtime + MuJoCo, plus the decoded goals for planners) and is the binding limit under WSL;
# bench_workers.py measures it.
WORKER_COST = {
    'df': dict(ram=2.5, vram=1.0),
    'goal': dict(ram=3.0, vram=1.2),
    'sequential': dict(ram=3.0, vram=1.2),
    'elite': dict(ram=3.0, vram=1.5),
    'mppi': dict(ram=3.0, vram=1.5),
    'mppi_noise': dict(ram=3.0, vram=1.5),
}
RAM_RESERVE_GIB = 4.0    # OS, the evaluator's main process, page cache for checkpoints
VRAM_RESERVE_GIB = 2.0   # display / other tenants / fragmentation
DEFAULT_MAX_WORKERS_PER_GPU = 16


def _read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return None


def cpu_info():
    logical = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    cores, model = set(), None
    text = _read('/proc/cpuinfo') or ''
    phys = core = None
    for line in text.splitlines() + ['']:
        key, _, value = line.partition(':')
        key, value = key.strip(), value.strip()
        if key == 'model name' and model is None:
            model = value
        elif key == 'physical id':
            phys = value
        elif key == 'core id':
            core = value
        elif not line.strip():
            if core is not None:
                cores.add((phys, core))
            phys = core = None
    physical = len(cores) or logical
    quota = None
    cpu_max = (_read('/sys/fs/cgroup/cpu.max') or '').split()
    if len(cpu_max) == 2 and cpu_max[0] != 'max':
        quota = int(cpu_max[0]) / int(cpu_max[1])
    usable = min(x for x in (logical, physical, quota) if x)
    return dict(model=model or platform.processor(), logical=logical, physical=physical,
                cgroup_quota=quota, usable_cores=int(usable))


def memory_info():
    info = {}
    for line in (_read('/proc/meminfo') or '').splitlines():
        key, _, value = line.partition(':')
        if key in ('MemTotal', 'MemAvailable', 'SwapTotal'):
            info[key] = int(value.split()[0]) * 1024
    total, available = info.get('MemTotal'), info.get('MemAvailable')
    limit = (_read('/sys/fs/cgroup/memory.max') or '').strip()
    cgroup = int(limit) if limit.isdigit() else None
    if cgroup and available:
        available = min(available, cgroup)
    return dict(total_gib=total and round(total / GIB, 1), available_gib=available and round(available / GIB, 1),
                swap_gib=round(info.get('SwapTotal', 0) / GIB, 1), cgroup_limit_gib=cgroup and round(cgroup / GIB, 1),
                wsl='microsoft' in (_read('/proc/version') or '').lower())


def _nvidia_smi(*args):
    exe = shutil.which('nvidia-smi')
    if exe is None:
        return None
    try:
        return subprocess.run([exe, *args], capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_info():
    """Physical GPUs as nvidia-smi indexes them (the ids --gpus expects)."""
    out = _nvidia_smi('--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,driver_version,'
                      'utilization.gpu', '--format=csv,noheader,nounits')
    if out is None:
        return []
    def num(s):
        try:
            return float(s)
        except ValueError:
            return None

    def gib(s):
        v = num(s)
        return None if v is None else round(v / 1024, 1)

    gpus = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) < 8 or not f[0].isdigit():
            continue
        gpus.append(dict(index=int(f[0]), uuid=f[1], name=f[2], memory_total_gib=gib(f[3]),
                         memory_used_gib=gib(f[4]), memory_free_gib=gib(f[5]),
                         driver=f[6], utilization_pct=num(f[7])))
    return gpus


def gpu_processes():
    """Compute processes already on the GPUs (may be empty under WSL even when busy)."""
    out = _nvidia_smi('--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader,nounits')
    if not out:
        return []
    rows = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) == 4:
            rows.append(dict(gpu_uuid=f[0], pid=f[1], name=f[2], used_mib=f[3]))
    return rows


def software_info(python):
    """Torch / CUDA / MuJoCo versions from the interpreter that will run the evaluator."""
    code = ('import json, torch, mujoco, numpy; print(json.dumps(dict(torch=torch.__version__, '
            'cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(), '
            'device_count=torch.cuda.device_count(), mujoco=mujoco.__version__, numpy=numpy.__version__)))')
    try:
        out = subprocess.run([python, '-c', code], capture_output=True, text=True, timeout=180, check=True)
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        return dict(error=f'{type(e).__name__}: {e}')


def snapshot(python=None):
    snap = dict(host=socket.gethostname(), platform=platform.platform(), cpu=cpu_info(), memory=memory_info(),
                gpus=gpu_info(), gpu_processes=gpu_processes(),
                env={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'MUJOCO_GL', 'PYOPENGL_PLATFORM',
                                                    'MUJOCO_EGL_DEVICE_ID', 'OMP_NUM_THREADS')})
    if python:
        snap['software'] = software_info(python)
    return snap


def recommend_workers(kinds, gpu_ids, snap, max_per_gpu=DEFAULT_MAX_WORKERS_PER_GPU, ram_per_worker=None,
                      vram_per_worker=None):
    """Largest worker count that every limit allows, for the most demanding of `kinds`.

    Returns (workers, limits) where limits maps each constraint to the count it allows.
    The same count is returned for every kind in `kinds`, so configurations whose agent_s
    is compared run under identical conditions.
    """
    ram_w = ram_per_worker or max(WORKER_COST[k]['ram'] for k in kinds)
    vram_w = vram_per_worker or max(WORKER_COST[k]['vram'] for k in kinds)
    limits = {}
    # One physical core per worker; one core left for the parent process and the OS.
    limits['cpu'] = max(1, snap['cpu']['usable_cores'] - 1)
    avail = snap['memory'].get('available_gib')
    if avail:
        limits['ram'] = max(1, int((avail - RAM_RESERVE_GIB) // ram_w))
    selected = [g for g in snap['gpus'] if g['index'] in gpu_ids and g['memory_free_gib'] is not None]
    if selected:
        # The evaluator assigns workers round-robin, so the smallest GPU bounds every GPU's share.
        per_gpu = min(int((g['memory_free_gib'] - VRAM_RESERVE_GIB) // vram_w) for g in selected)
        limits['vram'] = max(1, per_gpu) * len(gpu_ids)
    limits['gpu_compute'] = max_per_gpu * len(gpu_ids)
    workers = max(1, min(limits.values()))
    # Equal workers per GPU keeps per-GPU contention (and agent_s) uniform.
    if len(gpu_ids) > 1 and workers >= len(gpu_ids):
        workers -= workers % len(gpu_ids)
    return workers, dict(limits, ram_per_worker_gib=ram_w, vram_per_worker_gib=vram_w)


def describe(snap):
    cpu, mem = snap['cpu'], snap['memory']
    lines = [f"host {snap['host']}: {cpu['model']}, {cpu['physical']} physical / {cpu['logical']} logical cores"
             + (f", cgroup quota {cpu['cgroup_quota']:.1f}" if cpu['cgroup_quota'] else ''),
             f"RAM {mem['total_gib']} GiB total, {mem['available_gib']} GiB available"
             + (' (WSL: raise memory= in %UserProfile%\\.wslconfig to allow more workers)' if mem['wsl'] else '')]
    for g in snap['gpus']:
        lines.append(f"GPU {g['index']}: {g['name']}, {g['memory_free_gib']}/{g['memory_total_gib']} GiB free, "
                     f"util {g['utilization_pct']}%, driver {g['driver']}")
    if not snap['gpus']:
        lines.append('no GPU visible to nvidia-smi')
    if snap.get('gpu_processes'):
        lines.append(f"{len(snap['gpu_processes'])} compute process(es) already on the GPUs: timings would be contaminated")
    return '\n'.join(lines)
