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

[Historical, at branch assembly] No tests, training, benchmarks or evaluations were executed while assembling this branch.
[Update, Dec 14] The integrated suite has since been run and passed (next sections). The instructor later clarified that there is no
held-out test set: the official results are the 300-scene, seeds 0/2/3 validation evaluations already archived. No evaluation is pending.

## Released-model compatibility check — December 14, 2026
The direct inference comparison passed **192 checks**, all bitwise equal with zero maximum
absolute output difference. It loaded the same SHA256-verified released checkpoint into the
original jepa.py from d695fce and the integrated implementation. State-dict keys and values
also matched exactly.

Modes: CPU FP32, CUDA FP32, and evaluator CUDA autocast (BF16 on the RTX5090).
Inputs: real validation-goal RGB frames, one recorded on-policy state with 16 candidate action
sequences, and synthetic inputs for seeds0/6280 and context lengths1/2/3.
Compared: encoder outputs, action embeddings, direct predictions, 16-step rollouts,
sequential-scoring winner, arrival masks and progress for first/final goals.
Planner scoring used synthetic unit gaps identically on both sides.
No training, simulator episodes, benchmarks or official evaluations were run.

Result: [inference_compatibility.json](inference_compatibility.json).
Reproduce from this checkout (choose a new output path; existing results are not overwritten):
```bash
python -m scripts.wm_experiments.check_inference_compatibility \
  --data-root ~/projects/cis6280-final-project \
  --out runs/compatibility/released-jepa-repeat.json
```
Use the existing project virtual environment. Git history must contain d695fce.
The script records source/checkpoint/input hashes, software and GPU details.
This is strong direct evidence for the checked deterministic inference path, not a universal
proof, cross-hardware reproducibility claim, full-suite pass or new closed-loop score.
[Historical, superseded by the next section] The full integrated suite needed a clean rerun after simulator assets were connected.

## Integrated test run — December 14, 2026
Command: the manual integrated test command above (`python -m unittest discover -s tests -v`), on the `sarah/final-submission` checkout at 6c68aeb
(plus untracked simulator hand assets under `assets/sharpa`, which are fetched, not committed). Logs are preserved in
[`results/verification/test_logs/`](../../../results/verification/test_logs/).

| Run | Log | Result |
|---|---|---|
| 1 (19:44) | `integrated-20261214-194430_FAILED_missing_assets.log` | 206 tests in 43.426 s: **FAILED (failures=3, errors=9)**. Nine errors are `FileNotFoundError` for `assets/sharpa/wave_01/right_sharpa_wave/right_sharpa_wave.xml` (hand assets absent from the new checkout); three failures are in `test_recording_v2` (collector tests that also build the hand model). |
| 2 (19:48), after installing the hand assets | `integrated-20261214-194837_PASSED.log` | 206 tests in **61.388 s: OK** (exit status 0) |

The failing first run was an environment setup problem, not a code defect; no Python source was changed between runs. The 192-check released-model
inference comparison above also passed. Together these close the two items listed as pending earlier in this file. They do not constitute a new closed-loop score.
