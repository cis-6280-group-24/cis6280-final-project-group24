#!/usr/bin/env bash
# Exact command run by scripts/final_evaluation/launch.py
set -euo pipefail
cd /home/sarah/projects/cis6280-final-project/.worktrees/final-eval
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
/home/sarah/projects/cis6280-final-project/.venv/bin/python -m assignment.training.planning.evaluate /home/sarah/projects/cis6280-final-project/checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model /home/sarah/projects/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt --kind goal --goals /home/sarah/projects/cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz --scenes 300 --sample-seeds 0 2 3 --target-count 4 --horizon 1795 --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' --gpus 0 --workers 10 --out-dir /home/sarah/projects/cis6280-final-project/runs/final_evaluation/official_planner
