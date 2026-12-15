#!/usr/bin/env bash
set -euo pipefail
cd /home/sarah/projects/cis6280-final-project/.worktrees/final-eval
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
/home/sarah/projects/cis6280-final-project/.venv/bin/python -m assignment.training.planning.evaluate /home/sarah/projects/cis6280-final-project/assignment/training/shared_data/step-010000.pt --world-model /home/sarah/projects/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt --kind sequential --split val --start-seed 100670 --scenes 64 --sample-seeds 0 --target-count 4 --horizon 1795 --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.5}' --gpus 0 --workers 10 --out-dir /home/sarah/projects/cis6280-final-project/runs/wm-overnight-priority-v1/development-confirmation/sequential_released/seed-0/attempt-20261213T090919-471d4d/results --goals /home/sarah/projects/cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz


#!/usr/bin/env bash
set -euo pipefail
cd /home/sarah/projects/cis6280-final-project/.worktrees/final-eval
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
/home/sarah/projects/cis6280-final-project/.venv/bin/python -m assignment.training.planning.evaluate /home/sarah/projects/cis6280-final-project/assignment/training/shared_data/step-010000.pt --world-model /home/sarah/projects/cis6280-final-project/.worktrees/wm-strategies/runs/wm-local/equal-steps/teacher/final.pt --kind sequential --split val --start-seed 100670 --scenes 64 --sample-seeds 0 --target-count 4 --horizon 1795 --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.5}' --gpus 0 --workers 10 --out-dir /home/sarah/projects/cis6280-final-project/runs/wm-overnight-priority-v1/development-confirmation/sequential_teacher/seed-0/attempt-20261213T094217-1c5442/results --goals /home/sarah/projects/cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz


#!/usr/bin/env bash
set -euo pipefail
cd /home/sarah/projects/cis6280-final-project/.worktrees/final-eval
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
/home/sarah/projects/cis6280-final-project/.venv/bin/python -m assignment.training.planning.evaluate /home/sarah/projects/cis6280-final-project/assignment/training/shared_data/step-010000.pt --world-model /home/sarah/projects/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt --kind goal --split val --start-seed 100670 --scenes 64 --sample-seeds 0 --target-count 4 --horizon 1795 --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.5}' --gpus 0 --workers 10 --out-dir /home/sarah/projects/cis6280-final-project/runs/wm-overnight-priority-v1/development-confirmation/original_released/seed-0/attempt-20261213T083602-d506ee/results --goals /home/sarah/projects/cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz
