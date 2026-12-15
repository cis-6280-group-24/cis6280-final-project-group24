# Final placement-timing experiment

This follow-up is explicitly authorized after the earlier window study stopped.
It reuses that study's four early-state results and evaluates only four new states.
All code is in this experiments package; baseline files and prior results are preserved.

## Selection

Replay the archived raw action prefixes ending at:

- s100035-r0-t00625
- s100035-r2-t01110
- s100038-r0-t00645
- s100038-r2-t00695

Use the first increase to the archived final connected-tower count sustained for
five observations, when available. If the prefix ends sooner, use its final
contiguous count increase and explicitly record right-censoring. Select the
five-control-step boundary 1.0-1.4 seconds before that increase. Require the
initial count to be one below the endpoint count and between one and three,
exactly one newly joining member, nonzero hand contact on that object, horizontal
distance to the top tower object <=0.12 m, and absolute bottom-to-top gap <=0.15 m.
Validate the archived endpoint with bit-exact physics and RGB replay.

Selected states are steps 610, 1100, 630 and 680 respectively, with initial counts
1, 2, 1 and 1. At these times the joining box is already supported while still in
hand contact. Existing phase labels are placing, touch, placing, touch. This is a
validated **late placement/release approximation**, not a universal attempt detector.
Observed horizontal distances are 0.45-2.02 cm. Three source prefixes have fewer
than five post-transition observations; terminal stability is not established.

The sampler uses the unchanged pretrained GoalPlanningAgent with 16 candidates and
16 action blocks. New sampling seeds are stable per state (diagnostic root seed
20261113); early candidates retain their historical episode RNG. Continuation uses
the same per-state seed protocol (root 20261112) and unchanged LatentPolicyAgent as
the earlier sensitivity run. No oracle controls continuation.

## Commands

Run from the repository root in the existing WSL environment:

```bash
source .venv/bin/activate
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
EXP=assignment.training.planning.sarah.experiments
BASE=assignment/training/planning/sarah/experiments
OUT="$BASE/results/state_timing"

RUN_SIM_TESTS=1 python -m unittest "$EXP.tests" "$EXP.test_extended" "$EXP.test_state_timing" -v
python -m "$EXP.state_timing" scan --out "$OUT"
python -m "$EXP.state_timing" collect --out "$OUT"
python -m "$EXP.state_timing" audit --out "$OUT"

python -m "$EXP.extended" --source "$OUT/collected" --out "$OUT/smoke" \
  --states s100035-r0-t00610-timing --smoke

python -m "$EXP.extended" --source "$OUT/collected" --out "$OUT/evaluation" \
  --states s100035-r0-t00610-timing s100035-r2-t01100-timing \
           s100038-r0-t00630-timing s100038-r2-t00680-timing \
  --windows 8 16 24 --workers 2

python -m "$EXP.timing_report" --out "$OUT"
```

Existing collection is protected against accidental overwrite. Use a fresh OUT
for a full reproduction; use the report command alone to inspect completed results.
Commands and whole-command runtimes are also recorded as JSON under OUT.

## Validation and outputs

24 tests cover simulator restoration, candidate permutation, temporal alignment,
sampling, nested trajectory reuse, prefix history reconstruction and transition
censoring. New saved states undergo independent exact replay. The audit separately
recreates the pretrained candidate samples, RGB encodings, observation/action
contexts, normalization and model scores. The smoke executes two full eight-second
candidates plus 0.5-second continuation in both candidate orders before evaluation.

Every full candidate runs once through 24 seconds, measuring prefixes at 8/16/24;
the world model predicts only eight seconds. The comparison report distinguishes
any outcome difference from actual final count gains and loss-only differences.
All-tied states are excluded from informative oracle agreement. Initial member
loss and transient count loss are reported separately.

Generated report, comparison table, per-state/per-candidate CSVs and the comparison
plot are in results/state_timing/. Nested scan, collected, smoke and evaluation
folders contain the evidence, manifests and raw traces. All are Git-ignored.
No planner changes, training, commits, pushes or further runs follow this experiment.

## Completed results (2026-11-13)

| Window | Early states with distinct outcomes | Pre-release states with distinct outcomes | Pre-release candidates improving |
|---|---|---|---|
| 8s | 1/4 | 1/4 | 61/64 (95.3%) |
| 16s | 1/4 | 2/4 | 60/64 (93.8%) |
| 24s | 1/4 | 3/4 | 58/64 (90.6%) |

The practical selected window is **16 seconds**. Every new state has candidates
with a count gain at every window; no new state has only failure differences.
Additional differentiation at longer windows reflects delayed count losses, not
additional placements. Selection is task-optimal in all four states at 8/16s.
At 24s it misses the optimum in one state by one box (mean regret 0.25).
Informative-only agreement is 100%, 100%, 66.7%; ties remain extensive.

Mean final latent MSE is 0.019188 for new states versus 0.009214 for early states;
eight-second goal-oracle agreement is 50% versus 25%. Different heights, phases,
scenes and sampling realizations prevent causal interpretation. Late-release
selection favors observed successful source transitions, and count gains may
reflect releasing a box already on its support.

Full evaluation took 567.321s (9m27s), collection 210.691s (3m31s), and smoke
26.636s. Independent pretrained audit and all 24 tests passed. One initial scan
stopped because a source prefix was too short for five post-transition observations;
explicit right-censoring resolved it. No collection or evaluation failures followed.
The final report and plot are results/state_timing/report.md and
results/state_timing/plots/cohort-informativeness.png. No further run was launched.
