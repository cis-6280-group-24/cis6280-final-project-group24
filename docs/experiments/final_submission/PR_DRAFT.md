Title: Add world-model training study and final sequential-planner selection

## Summary
Adds the world-model fine-tuning study and its Colab/local continuation tools, and records the final
choice of updated s4a policy with the sequential planner and released smwm-c3 world model.
The final choice follows complete 300-scene evaluations with sample seeds 0, 2 and 3.
The earlier policy-only selection is retained as historical evidence and explicitly superseded.

## Type of Change
- [x] World model training / fine-tuning
- [x] Evaluation / experiments
- [x] Documentation / setup

## Changes Made
- Adds forcing strategies, objective ablations, durable checkpointing, manual experiment batches,
  Colab setup and local RTX5090 continuation.
- Adds staged evaluation orchestration with artifact hashes and verified result reuse.
- Records the final inference config, policy/model hashes, original evaluator JSONs and commands,
  and full-validation comparison tables in docs/experiments/final_submission/.
- Documents failed fine-tuning approaches and separates development, official validation and
  pending instructor-held-out evidence.

## Results
All local configurations below have 900 completed validation episodes.
| Configuration | Mean peak boxes | Success | Compute / local baseline |
|---|---:|---:|---:|
| Official planner (local control) | 1.1478 | 0.56% | 1.000 |
| Updated s4a policy-only | 2.2889 | 18.11% | 0.190 |
| Sequential + released WM (final choice) | 2.4344 | 21.11% | 0.967 |
| Sequential + teacher WM (5000 steps) | 2.3878 | 18.22% | 0.974 |

Published course reference scores are 1.27 and 1.41.
The selected method improves over policy-only by 0.14556 boxes
(descriptive paired scene-cluster 95% interval [0.04444, 0.24778]).
The released-versus-teacher interval includes zero. No held-out performance score is claimed.

## Testing
- Existing evaluations were manually executed by the user; completed result files and provenance
  are included. No new experiments were launched for the final documentation update.
- New functionality includes authored tests, but this PR description does not claim a full passing
  suite; implementation-time restrictions prohibited executing tests.
- Final documentation update checked copied official-report hashes against completion receipts.

## Notes for Reviewer
- The evaluated sequential planner/runtime is on sarah/final-evaluation at
  d695fcee00edc842defac725f4e0252794b6cb8c. This branch is NOT yet a standalone integration of
  all runtime and study changes; review/coordinate that dependency before merging/submitting.
- Checkpoints and datasets are external; hashes/configs are recorded.
- Historical development provenance is retrospective. Official runs have launch provenance.
- Policy-only was the earlier conservative workflow choice; the final manual choice follows
  the additional 900-episode results and does not retroactively change the earlier selection rule.
- Jilu's policy-stage ablations are documented in merged PR #7; the local reproduction gap remains unresolved.
- Codex assisted implementation, orchestration, analysis tooling and documentation; the user
  manually executed the reported experiments. Include a reviewed AI-use statement in the report.

## Next Steps
Freeze the complete submission/runtime references by the course deadline, then run the instructor's
December15 held-out command using this fixed method and submit the original JSONs by December17.
Do not tune on held-out outcomes or present validation scores as held-out Performance points.
