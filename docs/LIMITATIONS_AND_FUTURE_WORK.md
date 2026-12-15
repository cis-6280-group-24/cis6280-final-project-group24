# Limitations and future work

## Limitations
- **No held-out test set.** Per the instructor's clarification, results are the official validation evaluation (300 scenes, sample seeds 0, 2, 3) run by us. The selected configuration was chosen using the same validation scenes, so its score is optimistic relative to unseen scenes.
- **Selected configuration vs its alternatives.** +0.146 boxes over policy-only is statistically distinguishable; the released vs teacher world-model difference is not. The frozen selection rule's policy-only fallback differs from the manual final choice; both records are kept.
- **Small preliminary evaluations.** 1 to 64 scene studies cannot support significance claims; they are labelled preliminary everywhere.
- **Absolute scores are machine-specific.** Local measurements (one RTX 5090) are lower than published course and PR #7 numbers from other machines; hardware/environment differences are a possible explanation, not established. Conclusions rely on same-machine comparisons.
- **Teammate-reported policy numbers** (PR #7) have no raw JSONs in the repository.
- **Hardware specific.** Official runs used one RTX 5090 with 10 workers; timing ratios are only valid under those conditions. Cross-hardware reproducibility is not claimed.
- **External artifacts required** (checkpoints, goals, hand meshes). The S4a policy is a release asset in the private repository, so graders need repository access. See [ARTIFACTS](ARTIFACTS.md).

## Implemented (done)
Policy training improvements, sequential/elite-noise/MPPI planners, five+ world-model training strategies with offline and 64-scene closed-loop evaluation, official evaluation of four configurations.

## Blocked feasibility investigation
Contact-aware predictor fine-tuning: none of 628 on-policy shards has contact labels or saved simulator states, so no implementation, training or evaluation exists. Prerequisite: re-collect on-policy data saving contact supervision and replayable states.

## Unimplemented proposals
- Official 900-episode evaluation of S4a + goal16, elite-noise, noise MPPI (only screened at 32 scenes).
- Official evaluation of fine-tuned world models beyond teacher forcing (self, scheduled, diffusion variants were only screened offline and on 64 scenes).
- Recovery behaviour after a dropped box; planning that penalises predicted falls.
