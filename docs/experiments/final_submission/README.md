# Final configuration — December 14, 2026

The final selected configuration is **updated s4a policy + sequential planner + released smwm-c3 world model**.
The user approved this choice after the two complete 900-episode validation evaluations.
Machine-readable settings and hashes: [final_selection.json](final_selection.json).
This is a manual final selection based on broader validation evidence, not a rerun of the earlier
128-scene conservative selection rule.

The earlier runs/wm-overnight-priority-v1/selected.json and selection.md are preserved as historical
records of that rule's policy-only decision. They are superseded for submission by this document
and final_selection.json. Do not rewrite or relabel the original analyses.

## Official validation
All local rows use all 300 validation scenes with sample seeds 0, 2, 3 (900 episodes each).
Published reference scores are 1.27 (course policy) and 1.41 (course planner); these are not our local measurements.

| Configuration | Mean peak boxes | Success | Mean agent seconds | Ratio to local A |
|---|---:|---:|---:|---:|
| Local official planner A | 1.1478 | 0.56% | 154.819 | 1.000 |
| s4a policy-only | 2.2889 | 18.11% | 29.418 | 0.190 |
| **Sequential + released WM (selected)** | **2.4344** | **21.11%** | **149.681** | **0.967** |
| Sequential + teacher WM (5000 steps) | 2.3878 | 18.22% | 150.858 | 0.974 |

Selected minus policy-only: +0.14556 mean boxes; descriptive 95% paired scene-cluster bootstrap
interval [+0.04444, +0.24778]. Selected minus teacher: +0.04667, interval [-0.05000, +0.14111].
The latter does not establish a clear advantage over teacher. Intervals are unadjusted for
selection/multiple comparisons, and validation scenes overlap development scenes.

Original evaluator JSONs, commands, completion receipts and aggregate outputs are in
[evidence](evidence/). source_manifest.csv records original paths and copied-file hashes.
Do not confuse final_stable_stack (count) with a physical tower-height measurement.

## Frozen inference settings
Policy: assignment/training/shared_data/step-010000.pt (s4a, three-frame context).
World model: checkpoints/jepa/smwm-c3/model.pt (released, not fine-tuned).
Planner kind: sequential.
Config: candidates=16, generate=16, execute=1, tau=0.25, noise_scale=0.5.
Official validation: split val, start seed 100035, scenes300, sample seeds0/2/3,
target count4, horizon1795, GPU0 RTX5090, workers10.
Environment: MUJOCO_GL=egl, PYOPENGL_PLATFORM=egl, OMP_NUM_THREADS=1.
Inference precision behavior remains that of the recorded evaluator; FP32 predictor-training
settings must not be misrepresented as disabling all evaluator encoder autocast.

## Code freeze and reproducibility
This integrated branch, sarah/final-submission, contains both the evaluated planner/runtime and
the world-model study. A separate final-eval checkout is no longer required for the selected
configuration or for importing the study tests.
The original results were produced at d695fcee00edc842defac725f4e0252794b6cb8c; their code IDs and
archived commands are retained unchanged. They are not represented as evaluations of this new commit.
Policy training was already merged into main through PR #7.

The planner/evaluator, policy sampler and simulator files are unchanged from that evaluated
commit. The shared jepa.py includes the training branch's optional noise-conditioned models;
the selected released checkpoint uses the default deterministic path. Direct original-versus-integrated inference comparison passed 192 bitwise-equality checks
on CPU FP32, CUDA FP32 and evaluator CUDA autocast. See INTEGRATION.md and
inference_compatibility.json. The clean full-suite rerun passed (206 tests, 61.388 s); logs in results/verification/test_logs/.
See [INTEGRATION.md](INTEGRATION.md) for scope and manual validation commands.

Submit the reviewed integrated commit hash. External checkpoints, datasets and
simulator assets still require setup; code integration does not embed those artifacts.
Exact historical commands are copied under evidence/official/*/seed-*/attempt-*/command.sh.

## Run the selected configuration (Ubuntu / WSL)

The commands below are **manual reproduction instructions**, not a request to rerun the
already completed evaluations. A fresh 900-episode validation run takes approximately eight
hours on the measured RTX5090 setup. No training is needed for the selected configuration.

Prerequisites: the existing project Python environment with PyTorch/CUDA and MuJoCo/EGL,
this integrated checkout with simulator assets, the s4a policy checkpoint, released world model,
and validation goals at the paths below. This block does not install packages or download assets.
For a new machine, follow the repository simulator/setup instructions first and obtain the
external checkpoints; policy weights are not stored in Git (the S4a policy is a private-repository release asset: https://github.com/cis-6280-group-24/cis6280-final-project-group24/releases/tag/s4a-policy-step10000; download command in docs/ARTIFACTS.md).

Run this whole block in a WSL terminal. Change PROJECT if your project is installed elsewhere.
It uses a subshell so stopping on a failed check does not close your terminal.

```bash
(
set -euo pipefail
PROJECT="$HOME/projects/cis6280-final-project"
EVAL="$PROJECT/.worktrees/final-submission"
source "$PROJECT/.venv/bin/activate"
cd "$EVAL"

# Confirm the evaluated runtime is included in this integrated checkout.
git merge-base --is-ancestor d695fcee00edc842defac725f4e0252794b6cb8c HEAD
test -z "$(git diff --name-only HEAD)"
test -d assets/sharpa

# Verify the exact policy, released world model, and validation goals.
(
cd "$PROJECT"
sha256sum --check <<'HASHES'
97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338  assignment/training/shared_data/step-010000.pt
26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa  checkpoints/jepa/smwm-c3/model.pt
806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965  dataset/goals/scripted-val300-every80/goals.npz
HASHES
)

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# New directory per invocation; existing results are not overwritten.
mkdir -p "$PROJECT/runs"
OUT="$(mktemp -d "$PROJECT/runs/final-sequential-released-XXXXXXXX")"
printf 'Results directory: %s\n' "$OUT"

python -m scripts.final_evaluation.launch run \
  --config s4a_sequential16 \
  --data-root "$PROJECT" \
  --out-root "$OUT" \
  --gpus 0 \
  --workers 10 \
  --sample-seeds 0 2 3
)
```

The registered s4a_sequential16 configuration uses the updated policy, released world model,
sequential planner and the exact inference settings listed above. The launcher fixes the
official 300-scene validation protocol, target4 and horizon1795, records launch provenance and
hashes, and runs only this configuration. It does not train or launch the teacher configuration.

The output is under the printed directory's s4a_sequential16 subdirectory. Evaluator JSONs
contain per-episode metrics and mean agent_s; launches/ contains command.sh and launch.json.
To resume an interrupted reproduction, rerun the launcher with the SAME printed --out-root
rather than creating another directory. Complete sample seeds are reused; a partial seed may
need to run again. Do not launch a duplicate while the first invocation is still running.

The measured 0.967x ratio belongs to the archived evaluation. A reproduction's compute ratio
requires a compatible official baseline on the same GPU and worker count; do not transplant
this timing ratio to another machine.

For a new installation, clone sarah/final-submission as a single checkout
and set PROJECT (external data/environment) and EVAL (source checkout) accordingly. Follow its setup instructions for assets.
See the archived per-seed command.sh files for the exact direct evaluator invocations used
to produce the reported numbers.

## Validation and AI assistance
This update copied existing results, checked original report hashes against completion receipts,
and recorded final settings. No new training, simulations, benchmarks or tests were run.
Codex assisted code/orchestration, documentation and evidence preparation. Reported evaluations were run manually, and all documentation/results were human-reviewed. 
