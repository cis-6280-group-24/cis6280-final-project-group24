# Repository structure

## Before cleanup (integrated branch at `6c68aeb`, 205 tracked files)
`.devcontainer .github .gitignore README.md THIRD_PARTY.md assets assignment cube_pick docs pyproject.toml requirements-*.txt scripts tests`
(course main at `8c17e0c`: the same top-level layout, 104 tracked files). Results lived scattered under untracked `runs/`, `presentation_evidence/`,
`assignment/training/planning/sarah/` and several worktrees.

## After cleanup
```
README.md                      project entry point
docs/
  METHODS.md  REPRODUCIBILITY.md  FAILURE_ANALYSIS.md  LIMITATIONS_AND_FUTURE_WORK.md  ARTIFACTS.md  REPOSITORY_STRUCTURE.md
  experiments/                 historical experiment write-ups (unchanged)
    final_submission/          INTEGRATION.md, final_selection.json, evidence/ (original official archive, untouched)
results/                       navigation layer over all experiments (see results/README.md)
  experiment_manifest.csv  artifact_inventory.csv
  final/  baselines/  policy_experiments/  planner_experiments/  world_model_experiments/
  diagnostics/  preliminary/  analysis/  figures/  verification/
assignment/training/           planning/ (agents, sequential, elite_noise, evaluate)  training/ (policy, jepa, wm_strategies)  data/
scripts/                       final_evaluation/  wm_experiments/  run_s4a_planners.py  compare_evals.py  data/training CLIs
tests/                         206 unit/integration tests
cube_pick/  assets/            simulator and task code; hand meshes (fetched, not committed)
```

## Core source modules
| Path | Role |
|---|---|
| `assignment/training/planning/` | `agent.py` (policy-only and best-of-N goal agents), `sequential.py`, `elite_noise.py`, `goals.py`, `evaluate.py` (official evaluator) |
| `assignment/training/training/` | `policy.py`, `train_policy.py`, `jepa.py`, `wm_strategies.py`, `train_wm_strategies.py`, `evaluate_wm_strategies.py`, `finetune_onpolicy.py` |
| `assignment/training/data/` | on-policy collection, task definition, signals, scene split |
| `scripts/final_evaluation/` | Official-protocol launcher, config registry (A, B, C, D variants, R), aggregation |
| `scripts/wm_experiments/` | World-model study orchestration, closed-loop hand-off, inference-compatibility check |
| `scripts/run_s4a_planners.py` | S4a planner screening |
| `cube_pick/` | MuJoCo simulator and environments |

## Where evidence lives
- Original official evidence: `docs/experiments/final_submission/evidence/` (unmodified; results link to it).
- Experiment-level index: `results/experiment_manifest.csv`; per-file provenance: `results/artifact_inventory.csv`.
- External artifacts (checkpoints, goals, meshes): [ARTIFACTS](ARTIFACTS.md).

## What happened to files
From `results/analysis/inventory_summary.json` (1,433 source files inventoried): 812 copied into `results/*/archive/` (these 848 archived files now live in the release asset `results_archive.tar.gz`, not in Git), 178 indexed as identical content already present,
92 copied or indexed as Git objects, 351 left external (too large or raw data; referenced by path and hash). No files were moved and none deleted; original locations are unchanged.

## Branch integration (complete)
```mermaid
gitGraph
  commit id: "main 8c17e0c (PR #7)"
  branch sarah/final-evaluation
  commit id: "final-eval d695fce"
  branch sarah/wm-training-strategies
  commit id: "wm strategies f84410d"
  checkout main
  branch sarah/final-submission
  merge sarah/final-evaluation
  merge sarah/wm-training-strategies
  commit id: "6c68aeb compat check"
  commit id: "cleanup: results, docs, README"
```
`sarah/final-submission` already contains main, `sarah/final-evaluation` and `sarah/wm-training-strategies`. It has not been merged into main.
