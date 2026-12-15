# Sequential subgoal five-scene smoke benchmark

Descriptive paired results, policy seed 0; not statistical evidence of improvement.

| Metric | Baseline | Sequential |
|---|---:|---:|
| Mean peak boxes | 1.4 | 1.0 |
| Reached at least 1 | 100% | 40% |
| Reached at least 2 | 40% | 40% |
| Reached at least 3 | 0% | 20% |
| Reached at least 4 | 0% | 0% |
| Grasp rate | 100% | 100% |
| Total agent.step seconds | 129.8 | 129.1 |
| Evaluation wall seconds | 695.9 | 683.9 |

Mean paired peak difference (sequential minus baseline): -0.40 boxes.
Sequential selected differently from terminal scoring on 341/1795 batches (19.0%).
Batches with at least one predicted arrival: 459/1795.

| Scene | Baseline peak | Sequential peak | Difference |
|---|---:|---:|---:|
| 100035 | 2 | 2 | +0 |
| 100038 | 2 | 0 | -2 |
| 100057 | 1 | 0 | -1 |
| 100060 | 1 | 0 | -1 |
| 100069 | 1 | 3 | +2 |

Candidate disagreement is measured at sequential-visited states on identical proposals, not across diverged episodes.
Planning time includes observation encoding, candidate sampling and rollout; wall time also includes simulation and startup.
Both variants use the full 1795-step limit with existing Stage 5 termination behavior, eight-second predictions, and frozen checkpoints.
Peak count does not establish final retention; the five scenes and single policy seed cannot support general performance claims.
