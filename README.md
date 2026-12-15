# Improving Dexterous Box Stacking with World Models

CIS 6280 final project, Group 24. A simulated 22-joint Sharpa Wave hand must grasp and stack four boxes using only two wrist-camera RGB views.
The course provides a frozen latent world model and a diffusion-forcing action policy. We ask:

> With the simulator, task and metric fixed, how much can better **policy training**, **test-time planning** and **world-model predictor training** each improve stacking?

<p align="center"><img src="docs/env_demo.gif" width="460" alt="Four-box stacking (front and side views)" /></p>

## What we built
- **Policy training** (PR #7): lower sampling noise at inference, 3-frame history, success-only fine-tuning, resumable memory-efficient training. The `s4a` 10k-step policy is the selected policy.
- **Planners:** a sequential subgoal planner (selected), elite-noise refinement, action-space and noise-space MPPI, and larger candidate budgets, all on top of the course best-of-16 planner.
- **World-model training strategies:** teacher forcing, self-forcing, scheduled sampling, diffusion forcing, and horizon/ranking objectives, evaluated offline and in closed loop.
- **Evaluation tooling:** an official-protocol launcher with compute-ratio accounting, paired bootstrap comparisons, and a full results index.

**Selected configuration:** S4a policy + sequential planner + released `smwm-c3` world model (best-of-16 candidates, execute 1 block, tau 0.25, noise scale 0.5).

```mermaid
flowchart LR
  A[two wrist RGB views] --> B[frozen image encoder] --> C[latent]
  C --> D[S4a policy: 16 candidate action chunks]
  D --> E[world-model predictor: 16 blocks = 8 s ahead]
  F[subgoal images every 80 steps] --> G
  E --> G[sequential planner scores candidates]
  G -->|execute 1 block, replan| H[25-DoF action]
```

## Official results
Protocol (unchanged from the course): 300 validation scenes x sample seeds 0, 2, 3 = 900 episodes per configuration, 4 boxes, horizon 1795.
There is no held-out test set; these are the validation results we ran ourselves.

| Configuration | Mean peak boxes | Final stable stack | Success | Compute vs A |
|---|---:|---:|---:|---:|
| A: course best-of-16 planner | 1.148 | 0.968 | 0.56% | 1.000x |
| S4a policy only | 2.289 | 1.799 | 18.11% | 0.190x |
| **S4a + sequential + released world model** | **2.434** | **1.981** | **21.11%** | 0.967x |
| S4a + sequential + teacher-forced world model | 2.388 | 1.871 | 18.22% | 0.974x |

The selected configuration beats A by +1.287 boxes (95% CI [+1.183, +1.390]) and S4a policy-only by +0.146 [+0.044, +0.248]. Its advantage over the teacher-forced
world model (+0.047, [-0.050, +0.141]) is **not** statistically conclusive. Most of the improvement comes from the policy. Peak boxes overstate what survives: the final stable stack is lower.
Our local reference numbers are below the published ones (A: 1.148 vs 1.41); see [failure analysis](docs/FAILURE_ANALYSIS.md).

![Official comparison](results/figures/official_comparison.png)

## All experiments
137 experiments are indexed in [`results/experiment_manifest.csv`](results/experiment_manifest.csv) and described in [`results/README.md`](results/README.md): official runs, preliminary and
development evaluations, negative results (action-space MPPI, 32 candidates, several world-model strategies), diagnostics, and one blocked investigation (contact-aware fine-tuning:
no contact supervision exists in the 628 on-policy shards, so nothing was implemented or trained).

| Topic | Where |
|---|---|
| Methods | [`docs/METHODS.md`](docs/METHODS.md) |
| Failure analysis | [`docs/FAILURE_ANALYSIS.md`](docs/FAILURE_ANALYSIS.md) |
| Limitations and future work | [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md) |
| Reproduction | [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) |
| External artifacts | [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) |
| Repository layout | [`docs/REPOSITORY_STRUCTURE.md`](docs/REPOSITORY_STRUCTURE.md) |
| Original official evidence (untouched) | [`docs/experiments/final_submission/`](docs/experiments/final_submission/README.md) |

## Install and quick start
```bash
bash scripts/setup.sh                                   # environment + Sharpa Wave meshes
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
python -m unittest discover -s tests                    # 206 tests, about 1 minute
python -m scripts.final_evaluation.launch list          # registered evaluation configurations
```
Reproducing the selected configuration (about 8 GPU-hours) is described in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Simulator details: [`docs/SIMULATOR.md`](docs/SIMULATOR.md).

## External artifacts
Checkpoints, goals and meshes are not in Git. The released world model, validation goals and hand meshes are downloadable (see [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md)).
**The S4a policy checkpoint (`step-010000.pt`, SHA256 `97ee842d...f4ffb338`) does not yet have a public download link**; the three S4a rows above cannot be re-run from a fresh clone until it does.

## Repository map
`assignment/training/{planning,training,data}` (agents, planners, training, evaluator), `scripts/final_evaluation` and `scripts/wm_experiments` (launchers), `cube_pick` (simulator),
`tests`, `docs`, `results`. The original course assignment is in [`assignment/README.md`](assignment/README.md) (planning and training tracks).

## Limitations
Selected on the same validation scenes it is reported on; no held-out test; local baselines run about 16% below published values (cause unverified); the S4a checkpoint is not yet shared;
official timings are specific to one RTX 5090 with 10 workers. Details: [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md).

## Attribution and AI-tool disclosure
Simulator, course policy/world model, released datasets and the assignment scaffold come from the course staff (see [`THIRD_PARTY.md`](THIRD_PARTY.md)). Policy training (PR #7) was contributed by a teammate.
OpenAI Codex and Anthropic Claude Code assisted with code, orchestration, documentation and evidence preparation. Evaluations were run manually by the team; AI-assisted documentation should be
checked against the archived evaluator JSONs, which are the source of record.
