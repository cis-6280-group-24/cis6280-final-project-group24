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
The actual evaluated implementation is commit d695fcee00edc842defac725f4e0252794b6cb8c
on sarah/final-evaluation. Policy training was merged into main through PR #7.
The current branch supplies the world-model study, orchestration and final selection evidence.

**This documentation commit does not integrate those branches into one standalone submission checkout.**
For the code freeze, identify the evaluated commit above as the runtime source and this branch's
final-selection commit as the configuration/evidence record. If the submission requires one integrated
commit, integration remains necessary before declaring that requirement complete.
Checkpoints are external artifacts pinned by SHA256, not embedded in Git.

Exact commands are copied under evidence/official/*/seed-*/attempt-*/command.sh.
Their historical absolute paths identify the runs; adjust installation paths only when reproducing.
They are validation commands, not guesses at the unreleased held-out command.

## Validation and AI assistance
This update copied existing results, checked original report hashes against completion receipts,
and recorded final settings. No new training, simulations, benchmarks or tests were run.
Codex assisted code/orchestration, documentation and evidence preparation. Reported evaluations were run manually, and all documentation/results were human-reviewed. 
