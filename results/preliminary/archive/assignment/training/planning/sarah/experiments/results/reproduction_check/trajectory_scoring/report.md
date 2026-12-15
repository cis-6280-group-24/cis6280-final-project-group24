# Offline trajectory scoring

States: 8. Inference batches: 0. No new candidates or simulator trajectories. Prediction horizon: eight seconds; task labels: 8/16/24s.
Squared L2 distance uses original unnormalized latents and goals. Float32 reduction uses CPU for saved-array analysis; terminal scores must match saved baseline scores within rtol=1e-5, atol=1e-6 and reproduce the selected baseline candidate. Candidate joins use explicit IDs and input hashes.

| Alpha | Seconds | Changed selections | Improved | Worsened | Tied | Informative states | Mean regret |
|---|---|---|---|---|---|---|---|
| 0.0 | 8 | 4 | 0 | 0 | 8 | 2/8 | 0.0000 |
| 0.0 | 16 | 4 | 0 | 0 | 8 | 3/8 | 0.0000 |
| 0.0 | 24 | 4 | 0 | 0 | 8 | 4/8 | 0.1250 |
| 0.25 | 8 | 3 | 0 | 0 | 8 | 2/8 | 0.0000 |
| 0.25 | 16 | 3 | 0 | 0 | 8 | 3/8 | 0.0000 |
| 0.25 | 24 | 3 | 0 | 0 | 8 | 4/8 | 0.1250 |
| 0.5 | 8 | 1 | 0 | 0 | 8 | 2/8 | 0.0000 |
| 0.5 | 16 | 1 | 0 | 0 | 8 | 3/8 | 0.0000 |
| 0.5 | 24 | 1 | 0 | 0 | 8 | 4/8 | 0.1250 |
| 0.75 | 8 | 0 | 0 | 0 | 8 | 2/8 | 0.0000 |
| 0.75 | 16 | 0 | 0 | 0 | 8 | 3/8 | 0.0000 |
| 0.75 | 24 | 0 | 0 | 0 | 8 | 4/8 | 0.1250 |
| 1.0 | 8 | 0 | 0 | 0 | 8 | 2/8 | 0.0000 |
| 1.0 | 16 | 0 | 0 | 0 | 8 | 3/8 | 0.0000 |
| 1.0 | 24 | 0 | 0 | 0 | 8 | 4/8 | 0.1250 |

## Previously failing state

| Alpha | Candidate | Predicted terminal | Predicted mean | Counts 8/16/24 | Regrets 8/16/24 |
|---|---|---|---|---|---|
| 0.0 | 5 | 28.497658 | 24.406778 | [2, 2, 1] | [0, 0, 1] |
| 0.25 | 5 | 28.497658 | 24.406778 | [2, 2, 1] | [0, 0, 1] |
| 0.5 | 5 | 28.497658 | 24.406778 | [2, 2, 1] | [0, 0, 1] |
| 0.75 | 5 | 28.497658 | 24.406778 | [2, 2, 1] | [0, 0, 1] |
| 1.0 | 5 | 28.497658 | 24.406778 | [2, 2, 1] | [0, 0, 1] |

Recommendation: Retain the baseline: no mean task-regret gain at 24s in this sample.
Small retrospectively selected sample; repeated scenes and outcome ties limit inference. Offline selection is not a deployed closed-loop success rate.
See selections.csv, informative_selections.csv and candidates.csv for state-level evidence and retention.
