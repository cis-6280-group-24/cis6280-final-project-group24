"""Create small RANDOM checkpoint fixtures for software smoke tests only.

python -m assignment.training.planning.sarah.experiments.smoke_fixture
Never use these outputs to evaluate a research hypothesis.
"""
import os
from pathlib import Path
from assignment.training.planning.sarah.experiments.core.io import write_json, write_npz
from assignment.training.planning.sarah.experiments.core.replay import new_environment, tile
from assignment.training.planning.sarah.experiments.tests.test_core import tiny_checkpoints


def main():
    os.environ.setdefault("MUJOCO_GL","egl")
    os.environ.setdefault("PYOPENGL_PLATFORM","egl")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    out=Path(__file__).resolve().parents[1]/"results"/"random-fixture"
    out.mkdir(parents=True,exist_ok=True)
    policy,wm=tiny_checkpoints(out)
    env=new_environment(100038,dict(target_count=4,horizon=30,terminate_on_ground=False))
    try:
        initial=tile(env.env)
    finally:
        env.close()
    goals=out/"goals.npz"
    write_npz(goals,dict(seeds=np.array([100038]),init_frames=initial[None],
                        sub_frames=initial[None,None],sub_count=np.array([1])))
    write_json(out/"FIXTURE_ONLY.json",dict(warning="Random untrained models; software validation only"))
    print(f"Random fixtures written to {out}. NOT scientific evidence.")


if __name__=="__main__":
    main()
