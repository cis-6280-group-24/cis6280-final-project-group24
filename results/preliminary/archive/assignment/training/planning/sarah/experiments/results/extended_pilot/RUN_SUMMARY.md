# Final task-window sensitivity report

No tested window qualified. At 8, 16 and 24 seconds, only 1/4 states (25%)
had distinct final stacked-box counts; the requested practical criterion was 50%.
No window was selected, and no 32-second or further focused run was launched.

The run used four saved states (two with one box, one with two, one with three)
and the original 16 pretrained-policy candidates per state: 64 trajectories
simulated once to 24 seconds. World-model prediction stayed fixed at eight seconds.
Closed-loop continuation used the unchanged pretrained LatentPolicyAgent with
identical per-state seed protocol across candidates.

| Window | Distinct outcomes per state (1-box A, 1-box B, 2-box, 3-box) | Improving | Decreasing | Informative task agreement | Mean regret |
|---|---|---|---|---|---|
| 8s | 1, 1, 1, 2 | 0/64 | 1/64 | 100% (one state) | 0 |
| 16s | 1, 1, 1, 2 | 0/64 | 1/64 | 100% (one state) | 0 |
| 24s | 1, 1, 1, 2 | 0/64 | 1/64 | 100% (one state) | 0 |

No pair ordering changed. In the three-box state, candidate 1 went from two boxes
at 8s to one at 16/24s; the other 15 stayed at three. Longer evaluation exposed
loss severity without introducing more candidate discrimination.

One sampled one-box state precedes its next archived two-box observation by 37.5s.
This supports investigating event-timed state selection, but does not establish
when the next placement attempt began or isolate the cause of tied outcomes.
Lengthening these particular evaluations to 24s did not solve the limitation.

Validation: smoke passed with bit-exact reversed candidate order, including
continuation actions. All four sensitivity states matched saved pilot predictions,
scores, eight-second actual latents and physical trajectories exactly.
Both original pretrained checkpoints were explicitly loaded and identity-checked;
the world-model path override was used. No simulation failures occurred.

Runtime: continuation smoke 28.777s; sensitivity 595.120s (9m55s), two workers,
RTX 5090. No training or full benchmark. Internal and external command times are
stored separately; see command-runtime.json for whole-command wall time.

Files relative to this folder:
- sensitivity/report.md, summary.json, states.csv, candidates.csv
- sensitivity/plots/window-discrimination.png
- sensitivity/plots/state-outcomes-and-regret.png
- sensitivity/evaluated/ and traces/
- sensitivity/manifest.json, command.json, command-runtime.json, run.log
- smoke/ (the preceding correctness check)

Implementation/reproduction/API documentation: ../../EXTENDED.md.
The evaluator accepts external candidates and separate selected indices for reuse.
The optional timing collector was prepared but not executed; no new timing-state
results are claimed. No planner algorithm or baseline source was modified.

Future hypotheses only: trajectory-based progress scoring within the existing
8s prediction horizon, or a shorter candidate scoring horizon near placements.
Test on identical candidate sets with event-timed states; these results do not
establish either method's benefit.
