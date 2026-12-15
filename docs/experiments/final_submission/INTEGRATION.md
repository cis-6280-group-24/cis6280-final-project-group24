# Integrated submission branch

Branch: sarah/final-submission. Created from origin/main at 8c17e0c.
Merged origin/sarah/final-evaluation at d695fce, then origin/sarah/wm-training-strategies at f84410d.
Both merges completed without conflicts. Original branches, main, local results and unrelated
uncommitted work were not altered.

## Scope and compatibility
The selected s4a + sequential + released configuration is unchanged.
Static git comparison against d695fce found no differences in assignment/training/planning/,
assignment/training/training/policy.py, assignment/training/data/task.py or cube_pick/.
jepa.py differs because it includes optional diffusion-training support and a precision override.
For the released checkpoint, noise_cond=False, noise_target=False and AMP_OVERRIDE=None:
predict() retains the original computation, and rollout() uses the deterministic next_latent()
path with no extra noise draws. This is a static compatibility assessment, not a measured test result.
The original validation JSONs retain their original code IDs and provenance.

The historical overnight workflow now imports the evaluator from this checkout.
Its original local study paths and strict code/input pins still apply: do not rerun it against
completed historical output directories to rewrite old decisions. Use the selected configuration
launcher in README.md for new validation runs. It is not required to rerun completed validations
merely to view the existing results.

## Manual integrated test command
Run in WSL; tests may exercise simulator functionality. This is not the official evaluation.
The new worktree needs the simulator assets described in docs/SIMULATOR.md. Do not assume
untracked assets in another checkout are part of Git.

```bash
(
set -o pipefail
cd ~/projects/cis6280-final-project/.worktrees/final-submission || exit 1
source ~/projects/cis6280-final-project/.venv/bin/activate || exit 1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mkdir -p runs/test-logs
LOG="runs/test-logs/integrated-$(date +%Y%m%d-%H%M%S).log"
python -m unittest discover -s tests -v 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
printf '\nExit code: %s\nLog: %s/%s\n' "$STATUS" "$PWD" "$LOG"
exit "$STATUS"
)
```

No tests, training, benchmarks or evaluations were executed while assembling this branch.
Do not describe the integrated suite as passing until its actual output is reviewed.
Keep the final held-out results pending until the instructor command is run with the frozen method.
