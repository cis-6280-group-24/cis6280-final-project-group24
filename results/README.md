# Results index

Navigation layer over every experiment in this project. Nothing here changes a historical result:
the original official evaluator JSONs, launch commands, hashes and selection rules stay in
[`docs/experiments/final_submission/evidence/`](../docs/experiments/final_submission/evidence/) and are linked, not moved.

**Start here:** [`experiment_manifest.csv`](experiment_manifest.csv) has one row for each of the 137 identified
experiments (category, configuration, protocol, metrics, status, official/preliminary label, source commit,
original and archived evidence paths, limitations). Missing values are written `NA`, never estimated.

## How to read the labels

| Label | Meaning |
|---|---|
| **Official** | The course protocol: 300 validation scenes, sample seeds 0, 2, 3 = 900 episodes per configuration. Only four configurations (below) have this. |
| **Preliminary** | Any other evaluation: small scene counts, one seed, development screens, teammate-reported numbers. Useful for direction, not comparable to official rows. |
| **Training only** | A training run or offline prediction/ranking evaluation with no closed-loop stacking result. |
| **Blocked / failure** | Blocked = the experiment could not be run for a documented reason. Technical failure = a run that crashed; it is not a performance result. |

Metrics are kept distinct and are never substituted for each other: **mean peak boxes** (the most boxes ever
stacked in an episode), **final stable stack count** (boxes still stacked at the end), **success rate**
(all four stacked at the end) and physical tower height (not reported here).

## Official results (900 episodes each)

Verified against the raw evaluator JSONs ([`verification/official_recomputed_metrics.json`](verification/official_recomputed_metrics.json),
[`verification/official_archive_integrity.json`](verification/official_archive_integrity.json)).

| Configuration | Mean peak boxes | Final stable stack | Success | Mean agent s | Compute vs A |
|---|---:|---:|---:|---:|---:|
| A: reference planner (course policy, best-of-16) | 1.148 | 0.968 | 0.56% | 154.8 | 1.000x |
| S4a policy only (no planner) | 2.289 | 1.799 | 18.11% | 29.4 | 0.190x |
| **S4a + sequential planner + released world model (selected)** | **2.434** | **1.981** | **21.11%** | 149.7 | 0.967x |
| S4a + sequential planner + teacher-forced world model | 2.388 | 1.871 | 18.22% | 150.9 | 0.974x |

Paired differences use a 95% bootstrap that resamples scenes ([`analysis/paired_comparisons.csv`](analysis/paired_comparisons.csv)):

| Comparison (mean peak boxes) | Difference | 95% CI | Wins / ties / losses |
|---|---:|---|---|
| S4a policy only minus A | +1.141 | [+1.041, +1.240] | 608 / 168 / 124 |
| Sequential + released minus A | +1.287 | [+1.183, +1.390] | 617 / 178 / 105 |
| Sequential + released minus S4a policy only | +0.146 | [+0.044, +0.248] | 372 / 236 / 292 |
| Sequential + teacher minus S4a policy only | +0.099 | [-0.015, +0.214] | 366 / 206 / 328 |
| Sequential + released minus sequential + teacher | +0.047 | [-0.050, +0.141] | 325 / 270 / 305 |

On the same 900 episodes, sequential planning raises the S4a policy from 2.2889 to 2.4344 mean peak boxes (+6.36%) and success from 18.11% to 21.11% (+3.0 points). The released world model has the highest measured score, but its advantage over the teacher-forced model is not
statistically conclusive (interval includes zero). Selection record: [`final/sequential_released/`](final/sequential_released/summary.json),
[`final_selection.json`](../docs/experiments/final_submission/final_selection.json) and the frozen
[selection rule](../docs/experiments/final_submission/evidence/SELECTION_RULE.md). The final choice was a manual selection after the
900-episode comparisons; the frozen rule's policy-only fallback is recorded unchanged next to it.

Figures: [`figures/official_comparison.png`](figures/official_comparison.png),
[`figures/compute_vs_score.png`](figures/compute_vs_score.png), [`figures/official_paired_deltas.png`](figures/official_paired_deltas.png)
(regenerate with `python results/analysis/make_figures.py`).

## Experiment progression

1. **Course baselines** — released policy (`c1`) and best-of-16 goal planner. Published: 1.27 / 1.41 mean boxes.
   Locally measured as official configuration A: 1.148 on one RTX 5090 (published numbers come from other machines; see [FAILURE_ANALYSIS](../docs/FAILURE_ANALYSIS.md)).
2. **Diagnostics** (E01-E07, preliminary) — does the world model predict and rank candidates well enough to plan with?
   [`diagnostics/`](diagnostics/README.md).
3. **Planner experiments on the course policy** — action-space MPPI (negative), 16 vs 32 candidates, sequential subgoal scoring.
   [`planner_experiments/`](planner_experiments/README.md).
4. **Policy training (PR #7)** — lower sampling noise, 3-frame history, success-only fine-tuning: S4a policy reached 2.73
   mean boxes (teammate-reported, seed 0). [`policy_experiments/`](policy_experiments/README.md).
5. **Planner screen on the S4a policy** (32 scenes, preliminary) — goal16, goal32, sequential16, elite32, action MPPI, noise MPPI.
6. **World-model training strategies** — teacher forcing, self-forcing, scheduled sampling, diffusion forcing (plus ranking
   objectives); offline screens, 64-scene closed-loop development runs. [`world_model_experiments/`](world_model_experiments/README.md).
7. **Official evaluation** of the four final configurations (table above).
8. **Blocked:** contact-aware fine-tuning. All 628 on-policy shards lack contact supervision and saved simulator states, so no
   contact-aware predictor was implemented, trained or evaluated. Future work only (EXP-0131).

## Archived raw data
The bulk raw evidence (848 files, 10.2 MB compressed: per-scene JSONs, training logs, screens, branch histories) is **not in Git**; it is the asset `results_archive.tar.gz` of the private
[release `s4a-policy-step10000`](https://github.com/cis-6280-group-24/cis6280-final-project-group24/releases/tag/s4a-policy-step10000) (SHA256 `ae190f9a82c805f8f86a814f1f7f7bd9baca7a899ad5fff9670fa48a03aad2d4`). Paths in the manifest and inventory that start with `results/*/archive/` or `results/preliminary/` refer to locations inside that tarball.
Kept in Git for browsing: the presentation-evidence document and the planner-screen `comparison.md` files. Extract with:
```bash
gh release download s4a-policy-step10000 --repo cis-6280-group-24/cis6280-final-project-group24 --pattern results_archive.tar.gz
echo "ae190f9a82c805f8f86a814f1f7f7bd9baca7a899ad5fff9670fa48a03aad2d4  results_archive.tar.gz" | sha256sum --check
tar -xzf results_archive.tar.gz        # restores results/*/archive/ and results/preliminary/history/
```

## Layout

| Path | Contents |
|---|---|
| `experiment_manifest.csv` | One row per experiment (start here) |
| `artifact_inventory.csv` | 1,433 files: where each original lives, its archive copy, hash, disposition |
| `final/sequential_released/` | Selected configuration summary |
| `baselines/` | Reference planner A and S4a policy-only summaries |
| `policy_experiments/` | PR #7 report (teammate-reported) and index |
| `planner_experiments/` | Planner screens and comparisons; presentation-evidence document |
| `world_model_experiments/` | Strategy comparisons, official teacher summary |
| `diagnostics/` | Index of prediction/oracle/extended-task diagnostics (files live under `preliminary/`) |
| (archive only) `preliminary/` | Development evaluations and per-branch records, inside `results_archive.tar.gz` |
| `analysis/` | Derived CSVs, figure script, branch and checkpoint tables |
| `figures/` | Consolidated figures (official and preliminary clearly labelled in titles) |
| `verification/` | Hash checks, artifact-access checks, integrated test logs |

Large checkpoints, raw datasets and full training output directories are not committed; see
[ARTIFACTS](../docs/ARTIFACTS.md).
