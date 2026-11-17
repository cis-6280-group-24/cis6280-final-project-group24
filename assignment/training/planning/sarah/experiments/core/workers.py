"""Importable spawn-process entry points, using baseline EGL/GPU conventions."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os

def init_worker(counter, gpus, device):
    # Same spawn + one EGL device per process convention as baseline evaluate.py.
    if device == "cuda":
        from assignment.training.planning.evaluate import init_worker as initialize
        initialize(counter, gpus)
    else:
        with counter.get_lock():
            rank = counter.value
            counter.value += 1
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpus[rank % len(gpus)])
        import torch
        torch.set_num_threads(1)
    os.environ["PYOPENGL_PLATFORM"] = "egl"


def map_jobs(function, jobs, workers, gpus, device):
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value("i", 0), gpus, device)) as pool:
        return list(pool.map(function, jobs))
