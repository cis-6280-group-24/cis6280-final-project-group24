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

**Main comparison (same RTX 5090 setup, same 300 scenes x 3 sample seeds, same policy, world model, noise scale and evaluator commit):** adding sequential planning to the S4a policy raises
mean peak boxes from 2.2889 to 2.4344 (**+6.36%**, +0.146 boxes, paired 95% CI [+0.044, +0.248], 372 wins / 236 ties / 292 losses over 900 episodes) and success from 18.11% to 21.11% (**+3.0 percentage points**).
The scene identities were checked: both runs use the same 300 scene IDs in the same order for every sample seed. The interval resamples scenes; the gain is modest and the planner costs 5.1x the agent time of policy-only.
Against reference planner A the selected configuration gains +1.287 boxes [+1.183, +1.390]. Its advantage over the teacher-forced world model (+0.047, [-0.050, +0.141]) is **not** statistically conclusive.
Most of the improvement over A comes from the policy. Peak boxes overstate what survives: the final stable stack is lower.

Published reference numbers are reported separately and come from other machines: the course publishes 1.27 (policy) and 1.41 (planner) mean boxes, and PR #7 reports 2.73 for S4a policy-only on seed 0.
Our local measurements of the corresponding configurations (A: 1.148; S4a seed 0: 2.297) are lower. Differences in hardware and execution environment are a plausible explanation; we have not tested this.
Conclusions here rest on the within-machine comparisons above.

![Official comparison](results/figures/official_comparison.png)

## All experiments
(Raw per-scene results and logs are a release asset, `results_archive.tar.gz`; see [`results/README.md`](results/README.md#archived-raw-data).)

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
Checkpoints, goals and meshes are not in Git (see [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md)). The released world model, validation goals and hand meshes are public. The selected S4a policy
(`step-010000.pt`, 156,962,139 bytes, SHA256 `97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338`) is a [GitHub Release asset](https://github.com/cis-6280-group-24/cis6280-final-project-group24/releases/tag/s4a-policy-step10000) in this **private** repository, so graders need repository access to download it:
```bash
gh auth login                      # once; the account must have access to the private repository
gh release download s4a-policy-step10000 --repo cis-6280-group-24/cis6280-final-project-group24 \
   --pattern step-010000.pt --dir assignment/training/shared_data
echo "97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338  assignment/training/shared_data/step-010000.pt" | sha256sum --check
```

## Repository map
`assignment/training/{planning,training,data}` (agents, planners, training, evaluator), `scripts/final_evaluation` and `scripts/wm_experiments` (launchers), `cube_pick` (simulator),
`tests`, `docs`, `results`. The original course assignment is in [`assignment/README.md`](assignment/README.md) (planning and training tracks).

## Limitations
Selected on the same validation scenes it is reported on; no held-out test; the planner's gain over policy-only is modest; absolute scores were measured on one RTX 5090 and differ from published/PR #7 numbers from other machines;
official timings are specific to that setup (10 workers); the S4a checkpoint requires access to the private repository. Details: [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md).

## Attribution and AI-tool disclosure
Simulator, course policy/world model, released datasets and the assignment scaffold come from the course staff (see [`THIRD_PARTY.md`](THIRD_PARTY.md)). Policy training (PR #7) was contributed by a teammate.
OpenAI Codex and Anthropic Claude Code assisted with code, orchestration, documentation and evidence preparation. Evaluations were run manually by the team; AI-assisted documentation should be
checked against the archived evaluator JSONs, which are the source of record.
