# Offline trajectory scoring

Eight saved states, 16 unchanged candidates each. Four missing prediction arrays were recovered using four world-model batches; no candidate sampling or simulation. Terminal score validation passed before rescoring. See validation.json for exact errors, hashes and tolerances.

Scores use unnormalized encoder latents and summed squared L2 goal distance, matching baseline GPU float32 reduction. The mean includes all 16 future blocks (8 seconds), excluding the initial observation. Original goals and contexts are unchanged. Candidate joins use state ID and explicit source_candidate IDs, with uniqueness and mapping checks. Exact score ties use lowest candidate ID as baseline does; all ties are exposed in selections.csv.

| Alpha | Window | Changed selections | Improved | Worsened | Tied | Informative states | Mean regret |
|---|---|---|---|---|---|---|---|
| 0.0 | 8 | 4/8 | 0 | 0 | 8 | 2/8 | 0.000 |
| 0.0 | 16 | 4/8 | 0 | 0 | 8 | 3/8 | 0.000 |
| 0.0 | 24 | 4/8 | 0 | 0 | 8 | 4/8 | 0.125 |
| 0.25 | 8 | 3/8 | 0 | 0 | 8 | 2/8 | 0.000 |
| 0.25 | 16 | 3/8 | 0 | 0 | 8 | 3/8 | 0.000 |
| 0.25 | 24 | 3/8 | 0 | 0 | 8 | 4/8 | 0.125 |
| 0.5 | 8 | 1/8 | 0 | 0 | 8 | 2/8 | 0.000 |
| 0.5 | 16 | 1/8 | 0 | 0 | 8 | 3/8 | 0.000 |
| 0.5 | 24 | 1/8 | 0 | 0 | 8 | 4/8 | 0.125 |
| 0.75 | 8 | 0/8 | 0 | 0 | 8 | 2/8 | 0.000 |
| 0.75 | 16 | 0/8 | 0 | 0 | 8 | 3/8 | 0.000 |
| 0.75 | 24 | 0/8 | 0 | 0 | 8 | 4/8 | 0.125 |
| 1.0 | 8 | 0/8 | 0 | 0 | 8 | 2/8 | 0.000 |
| 1.0 | 16 | 0/8 | 0 | 0 | 8 | 3/8 | 0.000 |
| 1.0 | 24 | 0/8 | 0 | 0 | 8 | 4/8 | 0.125 |

## Previously failing state

| Alpha | Candidate | Terminal distance | Mean trajectory distance | Counts 8/16/24 | Regrets 8/16/24 |
|---|---|---|---|---|---|
| 0.0 | 5 | 28.497658 | 24.406776 | [2, 2, 1] | [0, 0, 1] |
| 0.25 | 5 | 28.497658 | 24.406776 | [2, 2, 1] | [0, 0, 1] |
| 0.5 | 5 | 28.497658 | 24.406776 | [2, 2, 1] | [0, 0, 1] |
| 0.75 | 5 | 28.497658 | 24.406776 | [2, 2, 1] | [0, 0, 1] |
| 1.0 | 5 | 28.497658 | 24.406776 | [2, 2, 1] | [0, 0, 1] |

Per-state details, including every informative state, score ties and retention, are in selections.csv and informative_selections.csv. candidates.csv gives all 128 candidates at three windows. Retention distinguishes initial connected-count preservation, initial member retention, and preservation of the count reached at 8s.

These are retrospective, selected states with repeated scenes and extensive outcome ties. A different latent ranking is not necessarily better task ranking. The 16/24s outcomes include the original fixed continuation, not a newly deployed closed-loop trajectory scorer. No statistical significance or generalization is established.

Reproduce from repository root: python -m assignment.training.planning.sarah.experiments.trajectory_analysis.run (requires a fresh output directory; refuses overwrite).

## Findings and recommendation

Retain the baseline. Alpha 0, 0.25, 0.5, 0.75 and 1 change selection in 4, 3, 1, 0 and 0 of eight states respectively, but every selected task outcome ties the baseline at every evaluation window. All alphas tie descriptively for best performance: mean regret is zero at 16s and 0.125 boxes at 24s. Only 2/8, 3/8 and 4/8 states have distinguishable candidate outcomes at 8/16/24s. There are no exact baseline score ties to resolve and no observed task-ranking mistake is corrected.

For s100038-r0-t00630-timing, every alpha retains candidate 5. It ends at 2, 2 and 1 boxes at 8/16/24s, with regret 0, 0 and 1. The proposed mean-distance blend therefore does not avoid the delayed failure. All eight recomputed terminal score vectors match their saved values exactly (maximum absolute error zero).

This sample supplies no observed task benefit sufficient to justify implementing this objective in the closed-loop planner. It does not establish that all trajectory-aware objectives are ineffective. No follow-up experiments were run.
