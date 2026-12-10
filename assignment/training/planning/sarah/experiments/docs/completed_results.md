# Completed results: do not rerun these by default

| Study | Completed evidence | Interpretation |
|---|---|---|
| Pretrained smoke | Real checkpoint loading, exact replay and temporal alignment | Implementation fidelity |
| Five-scene pilot | 25 states, 400 eight-second candidates | Error increases descriptively with height; 24/25 task sets tied |
| Early-state windows | 4 states, 64 trajectories to 24s | Only 1/4 informative at every window |
| Release-state windows | 4 new states, 64 trajectories | 1/4, 2/4, 3/4 informative at 8/16/24s; practical window16s |
| Trajectory scoring | Five alpha values, 8 states, 128 existing candidates | Selection changes, no task outcome changes; candidate5 failure remains |
| Offline failure timeline | Candidate5 versus 14 retaining alternatives | Count transition21.3s; no unusually high average eight-second MSE |
| Paired continuation | Identical eight-second endpoint; policy versus baseline planner | Count drops21.3s versus22.4s; both end1 at24s |

The paired physical logs clarify that the policy-arm count loss is hand-contact
exclusion while the upper box remains supported. It is not evidence of a fall.
The planner later removes support while moving the upper box upward. Do not call
both events collapse based solely on the connected-tower count.

Reports and raw evidence are in the corresponding bundle folders. See
[historical validation](VALIDATION.md), [window study](EXTENDED.md) and
[state selection](STATE_TIMING.md). Findings are descriptive for small selected
samples; no population claim or longer-than-eight-second world-model prediction
was established. No trajectory-score change was deployed as a new planner.
