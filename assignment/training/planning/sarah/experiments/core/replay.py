"""Exact in-process snapshots and validated action-prefix replay across processes."""
import copy
import numpy as np

# All Python state mutated by ordinary step/stop in MixedStackEnv and its parents.
FIELDS = ("targets", "elapsed_steps", "start_time", "status", "stop_reason",
          "finalization_steps", "history", "retreat_xy", "lift_steps", "withdraw_steps")


def tile(sim):
    return np.concatenate(list(sim.render()), axis=1)


def integration(sim):
    import mujoco
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    result = np.empty(mujoco.mj_stateSize(sim.model, spec), np.float64)
    mujoco.mj_getState(sim.model, sim.data, result, spec)
    return result


class Snapshot:
    """Copy all MjData, including derived quantities, solver state and warnings.

    No mj_forward is needed, so a restore cannot perturb the solver warm start or
    camera transforms. The model is constant during ordinary actuator-only steps.
    """
    def __init__(self, sim):
        self.data = copy.deepcopy(sim.data)
        self.attrs = {k: copy.deepcopy(getattr(sim, k)) for k in FIELDS if hasattr(sim, k)}

    def restore(self, sim):
        import mujoco
        mujoco.mj_copyData(sim.data, sim.model, self.data)
        for key in FIELDS:
            if key in self.attrs:
                setattr(sim, key, copy.deepcopy(self.attrs[key]))
            elif hasattr(sim, key):
                delattr(sim, key)


def current_tower(sim):
    from assignment.training.data.signals import tower
    members, height = tower(sim.history[-1], (sim.config.goal_x, sim.config.goal_y),
                            sim.config.goal_half_width)
    return int(members.sum()), float(height), members.copy()


def new_environment(scene, task_config):
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(**task_config), int(scene))
    env.reset(("init", int(scene)))
    env.env.resolution = 128
    return env


def replay_state(record, meta):
    """Replay raw actions, not policy sampling. Reject mismatches, never approximate."""
    env = new_environment(meta["scene"], meta["task"])
    try:
        for action in record["prefix_actions"]:
            env.step(action)
        sim = env.env
        if not np.array_equal(integration(sim), record["integration"]):
            raise RuntimeError("Exact physics replay failed; use the original software/hardware")
        if not np.array_equal(tile(sim), record["frame"]):
            raise RuntimeError("Exact camera replay failed; renderer/software may have changed")
        count, _, _ = current_tower(sim)
        if count != meta["initial_count"]:
            raise RuntimeError("Current tower count differs after replay")
        return env
    except BaseException:
        env.close()
        raise


def execute_candidates(sim, raw, encode, order=None):
    """One independent full chunk per candidate. Release RGB after each block."""
    raw = np.asarray(raw)
    if raw.ndim != 4 or raw.shape[2:] != (5, 25) or raw.dtype != np.float32:
        raise ValueError("Raw actions must be float32 (N,H,5,25)")
    if not np.isfinite(raw).all() or np.max(np.abs(raw)) > 1:
        raise ValueError("Raw actions must be finite in [-1,1]")
    n, horizon = raw.shape[:2]
    order = list(range(n)) if order is None else list(order)
    if sorted(order) != list(range(n)):
        raise ValueError("Order must be a permutation of candidates")
    if sim.status != "running" or sim.elapsed_steps + horizon*5 > sim.max_steps:
        raise ValueError("Not enough simulator time for a full fixed-horizon rollout")
    snap = Snapshot(sim)
    actual = [None]*n
    counts = np.empty((n, horizon*5+1), np.int16)
    heights = np.empty_like(counts, dtype=np.float64)
    retained = np.empty_like(counts)
    initial_members = current_tower(sim)[2]
    try:
        for c in order:
            snap.restore(sim)
            latents = []
            count, height, members = current_tower(sim)
            counts[c, 0], heights[c, 0] = count, height
            retained[c, 0] = np.sum(initial_members & members)
            for b, block in enumerate(raw[c]):
                for k, action in enumerate(block):
                    sim.step(action)
                    count, height, members = current_tower(sim)
                    idx = 1+b*5+k
                    counts[c, idx], heights[c, idx] = count, height
                    retained[c, idx] = np.sum(initial_members & members)
                # Prediction step b+1 corresponds to observation after block b,
                # never to the initial frame or an intermediate control step.
                latents.append(np.asarray(encode(tile(sim)[None]))[0])
            actual[c] = np.stack(latents)
    finally:
        snap.restore(sim)
    return np.stack(actual), counts, heights, retained
