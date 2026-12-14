#!/usr/bin/env bash
set -euo pipefail
cd /home/sarah/projects/cis6280-final-project/.worktrees/final-eval
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
/home/sarah/projects/cis6280-final-project/.venv/bin/python -m assignment.training.planning.evaluate /home/sarah/projects/cis6280-final-project/assignment/training/shared_data/step-010000.pt --world-model /home/sarah/projects/cis6280-final-project/.worktrees/wm-strategies/runs/wm-local/equal-steps/teacher/final.pt --kind sequential --split val --start-seed 100035 --scenes 300 --sample-seeds 3 --target-count 4 --horizon 1795 --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.5}' --gpus 0 --workers 10 --out-dir /home/sarah/projects/cis6280-final-project/runs/wm-overnight-priority-v1/two-configs-official/official/sequential_teacher/seed-3/attempt-20261214T140218-abc0b0/results --goals /home/sarah/projects/cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz
