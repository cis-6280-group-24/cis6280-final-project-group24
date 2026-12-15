# Offline failure timeline: s100038-r0-t00630-timing

## Finding

Candidate 5 loses one counted tower member at **21.3 seconds**, during policy-only continuation.
The recorded count is two through 21.2s and one from 21.3s through 24s. Thus the
transition occurs within the control interval (21.2, 21.3] seconds, not at a known
finer physical instant. It occurs 13.3s after continuation starts, beyond the
eight-second world-model prediction horizon.

No inference, policy sampling, simulator replay, training or new evaluation was
performed. All calculations use saved arrays; input hashes were checked before
and after. Candidate IDs, state hash, goal embedding, array shapes and terminal
baseline scores were validated. Diagnostic arithmetic uses float64 on saved
float32 latents; terminal score reproduction passes rtol=atol=1e-6.

## Physical observations and comparison group

Candidate 5 first reaches two boxes at 1.4s. Fourteen candidates retain two boxes
at 24s: 0,1,2,3,4,6,7,8,9,10,11,12,13,15. They acquire the second counted box
between 1.1 and 1.6s; candidate 2 has an early brief count fluctuation. Candidate 14
is excluded from that retaining group: it drops to one at 13.2s and ends at zero.

Candidate 5 retains the one original tower member throughout. The count reduction
therefore removes the additional counted member from the counted tower; it does
not show loss of the original member. Retention tracks only members at the initial
saved state, not every subsequently added object.

From 8s through 21.2s, candidate 5's tower height stays approximately 0.109983m.
At 21.3s it becomes 0.055616m. These are heights of the currently counted tower,
not a complete object-position history. Neither the abrupt height change nor the
count change proves that a box physically fell: hand contact or a support/component
change can remove an object from this metric. Candidate-continuation contacts,
poses and RGB frames were not saved.

## Prediction and goal scoring through eight seconds

| Metric | Candidate 5 | Comparison |
|---|---:|---|
| Mean latent MSE over 16 blocks | 0.019015 | Retaining candidates: 0.020776-0.033503 |
| Final latent MSE | 0.029999 | Full per-candidate values in candidate_summary.csv |
| Predicted terminal squared goal distance | 28.497659 | Lowest among all 16 |
| Actual terminal squared goal distance | 41.730912 | Lowest among all 16 |
| Mean predicted trajectory goal distance | 24.406779 | The previous alpha sweep still chose candidate 5 for every alpha |
| Mean actual trajectory goal distance | 29.536411 | Descriptive, not the baseline objective |

There is real prediction error and optimistic goal-distance estimation. However,
candidate 5 has lower horizon-average MSE than every retaining comparator and is
the actual eight-second terminal goal oracle. At eight seconds all candidates have
two boxes. The observed delayed failure is therefore not explained by a wrong
terminal-goal ranking at eight seconds, nor by unusually high average latent MSE.
The complete 0.5-second MSE and predicted/actual goal-distance curves are plotted
and saved in latent_curves.csv. These curves end at eight seconds; no latent
observations were saved during the later continuation.

## Observable action warnings

Actions are the saved normalized/clipped 25-dimensional commands, not physical
forces, velocities or object motion. We compare command RMS and RMS changes
between consecutive control steps, including block boundaries.

During 20.0-21.2s, candidate 5's average command RMS is 0.06270, within the
retaining candidates' 0.02399-0.16733 range. Its average action-change RMS is
0.04800, within their 0.01449-0.22482 range. The command applied over 21.2-21.3s
has RMS 0.04743 and change RMS 0.03318; both are also within comparator ranges.

Its 8-16s average command RMS is marginally above all retaining candidates
(0.114672 versus maximum 0.114518), but this tiny retrospective difference is
not a validated warning signal. Action-change magnitude overlaps the retaining
group. There is no count, initial-member-retention or tower-height warning before
the final transition, and these aggregate action statistics provide no clear
pre-loss outlier. Directional or joint-specific effects remain possible; aggregate
RMS cannot establish safety or causation. Comparators are selected retrospectively
by their outcomes and are not matched physical-state controls.

## Interpretation and next experiment recommendation

- **Model prediction error:** present within eight seconds, but not demonstrated
  to cause this failure. The failing candidate is predicted more accurately on
  average than the retaining candidates.
- **Scoring limitation:** the original terminal-distance score and tested
  terminal/mean blend do not distinguish delayed retention. Even exact
  eight-second terminal goal ranking selects candidate 5 here.
- **Continuation:** the observable loss occurs under policy-only control, well
  after the model horizon. Earlier actions may have created vulnerability, but
  saved data cannot separate that hypothesis from subsequent control or contact
  effects. No claim of physical collapse or causal blame is supported.

The most useful next planner experiment would be a **small paired continuation
comparison from the same saved eight-second endpoint of candidate 5**, keeping
the original first-eight-second actions fixed: compare the existing policy-only
continuation with the unchanged GoalPlanningAgent replanning every 0.5s. Record
object poses, contact/support relationships and counted membership around any
loss. This would test whether world-model-based replanning changes retention and
provide missing event evidence. Retain an eight-second prediction horizon and
avoid training initially. This is a recommendation only; no such run was launched.
A single seed would establish a paired case result, not general superiority.

## Files and reproduction

- latent-goal-trajectories.png: three panels of MSE and predicted/actual goal distance.
- failure-timeline.png: counts, initial-member retention, tower height and command RMS.
- latent_curves.csv: all 16 candidates at every predicted/observed latent block.
- physical_action_timeline.csv: all 16 candidates at every saved control time.
- candidate_summary.csv, action_windows.csv, evidence.json: numeric comparisons and source hashes.

From repository root:
`python -m assignment.training.planning.sarah.experiments.failure_analysis.run`

The script refuses to overwrite its output directory. This report interprets that
script's saved numeric outputs. All output is under results/failure_timeline and
remains Git-ignored. Baseline files and original artifacts are unchanged.
