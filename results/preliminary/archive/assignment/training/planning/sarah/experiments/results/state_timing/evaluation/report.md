# Extended task-window diagnostic

Original candidates and world-model predictions span eight seconds. After those candidates, the unchanged pretrained LatentPolicyAgent continues closed-loop, sampling one chunk and executing its first block every 0.5 seconds. Outcomes measure this standardized continuation, not globally optimal long-term actions.

Completed 4 states and 64 candidate trajectories. Failures: 0.

| Total seconds | States | Distinguishable states | Improving candidates | Decreasing candidates | Oracle agreement (informative states only) | Mean task regret | Changed pair relations vs 8s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 25.0% | 95.3% | 1.6% | 100.0% | 0.000 | 0.0% |
| 16 | 4 | 50.0% | 93.8% | 3.1% | 100.0% | 0.000 | 3.5% |
| 24 | 4 | 75.0% | 90.6% | 4.7% | 66.7% | 0.250 | 9.4% |

Shortest window meeting the practical 50% criterion: **16.0 seconds**.
This is a practical selection heuristic, not a statistical significance threshold.

All-tied states are explicitly uninformative. Their raw tie-aware oracle agreement can be 100%, but they are excluded from the informative-only agreement column. Increasing/decreasing fractions compare final current count with the initial count. Peak count, transient loss, height and member retention are separate CSV fields.

Pair-relation changes include ties becoming ordered; strict reversals among previously and currently ordered pairs are recorded separately. Predicted-score/task-rank correlations are undefined when task outcomes are constant. Eight-second prediction MSE and goal-oracle measurements remain attached to every state and are not recomputed at longer model horizons.

Each candidate is simulated once to the longest requested window, and all shorter measurements are prefixes of that same run. Continuation receives actual image history and the same per-state seed for every candidate. No task metrics or oracle results enter the controller.

Samples are small and selected, with repeated scenes and rare taller states. Descriptive percentages do not establish causation. State timing and stochastic continuation can matter as much as window length. See the final run summary for the timing comparison and stopping decision.

Runtime per state is in evaluated/*.json. Cumulative per-window candidate simulation times are in states.csv; they are nested times and must not be added together. Full command wall time is recorded in runtime.json. No videos or checkpoints are generated.
