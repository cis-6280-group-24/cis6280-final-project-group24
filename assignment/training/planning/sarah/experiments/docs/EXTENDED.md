# Extended task evaluation

## Result and stopping decision

The completed four-state sensitivity run tested 16 saved pretrained-policy candidates
per state at 8, 16 and 24 seconds. Each candidate was simulated once to 24 seconds;
shorter outcomes came from the same trajectory. Only one of four states had distinct
final counts at every window (25%, below the practical 50% criterion).
**No evaluation window was selected.** No 32-second run or additional focused
collection/evaluation was launched. This follows the requested stopping rule when
none of the tested windows meaningfully separates outcomes.

| Total seconds | States with distinct outcomes | Candidates improving / decreasing | Mean task regret | Pair-order changes vs 8s |
|---|---|---|---|---|
| 8 | 1/4 | 0/64 / 1/64 | 0 | 0% |
| 16 | 1/4 | 0/64 / 1/64 | 0 | 0% |
| 24 | 1/4 | 0/64 / 1/64 | 0 | 0% |

All 16 candidates remained at one box in each of the two height-1 states, and
at two boxes in the height-2 state. In the height-3 state, 15 remained at three
boxes; candidate 1 ended at two boxes at 8 seconds and one box at 16/24 seconds.
Thus longer evaluation revealed greater loss severity, but no new ordered pairs.
The selected candidate was task-optimal at all windows. Agreement was 100% even
after excluding all-tied states, but this leaves only one informative state with
15 optimal candidates. It is weak evidence about selection quality.

The selected states were s100035-r0-t00250 (1 box), s100057-r0-t00255 (1),
s100038-r0-t00645 (2), and s100035-r2-t01110 (3). They are selected observations
from three scenes, not independent random samples. At step 250 in scene 100035,
the next archived higher-count observation is step 625, 37.5 seconds later.
This is an observation interval, not a measured time to the next placement attempt.
Earliest qualifying tower states can precede the next useful manipulation decision.
The results show that extending these rollouts to 24 seconds did not solve the
ties; they do not isolate state timing, candidate availability, or continuation
behavior as the cause. A future evaluation should sample near placement attempts.

## Controller and temporal alignment

The world-model horizon stays at 16 five-control-step blocks (8 seconds).
Original saved candidates are reused without resampling. The first 8 seconds
execute each complete candidate open-loop. Remaining time uses the unchanged
pretrained LatentPolicyAgent, generating 16 blocks and executing the first block,
then observing and resampling every 0.5 seconds. This is a fixed continuation
method; actions may differ because each candidate produces different observations.
A stable per-state seed is reset for every candidate, independent of candidate
index or requested measurement window. No oracle outcome enters the controller.

Both checkpoints are explicitly loaded using the source manifest, including the
world-model override rather than the obsolete path embedded in the policy.
Checkpoint, goal, package and baseline/physics-source identities are verified.
Before continuation, the current endpoint is excluded from previous policy history;
the controller's first step appends that endpoint exactly once.
Predicted block k and actual latent k both refer to the observation after the
same five control actions. All four sensitivity states reproduced original pilot
predictions, scores, actual 8-second latents, and physical traces bit-for-bit.

The two-candidate pretrained smoke ran through 8.5 seconds and repeated in reverse
order. Actual latents, counts, heights, member retention and continuation actions
were exactly equal. It passed before the sensitivity run.

## Reproduce

Use the existing WSL environment from the repository root; no new environment or
training is needed.

```bash
source .venv/bin/activate
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
EXP=assignment.training.planning.sarah.experiments
BASE=assignment/training/planning/sarah/experiments

python -m "$EXP.extended" --source "$BASE/results/pilot" \
  --out "$BASE/results/extended_pilot/smoke" --smoke

python -m "$EXP.extended" --source "$BASE/results/pilot" \
  --out "$BASE/results/extended_pilot/sensitivity" --windows 8 16 24 --workers 2

# Regenerate tables/plots from completed evaluations without simulation:
python -m "$EXP.extended" --out "$BASE/results/extended_pilot/sensitivity" --report-only

RUN_SIM_TESTS=1 python -m unittest "$EXP.tests" "$EXP.test_extended" -v
```

A new run after code/provenance changes requires a fresh output directory; the saved
manifest remains the record of the original run. The optional timing-state collector
and its additional test were added while sensitivity ran; the evaluation modules
used by that run were unchanged.

Measured wall time: pretrained continuation smoke 28.777 seconds; sensitivity
595.120 seconds (9 minutes 55 seconds), with two workers on the RTX 5090.
Both commands exited successfully; no state failures occurred.
Per-state runtimes overlap across workers and should not be summed as wall time.
Per-window simulation times are cumulative nested measurements, not independent
benchmark runtimes.

## Outputs

Under results/extended_pilot/:

- RUN_SUMMARY.md: final interpretation, stopping decision and paths.
- smoke/: smoke report, verification flags, traces and command runtime.
- sensitivity/report.md and summary.json: window comparison and selection result.
- sensitivity/states.csv and candidates.csv: state/candidate outcomes, tie sets,
  regret, rank changes, height/retention, and original eight-second prediction metrics.
- sensitivity/plots/window-discrimination.png
- sensitivity/plots/state-outcomes-and-regret.png
- sensitivity/evaluated/ and traces/: per-state JSON and complete audit arrays.
- sensitivity/manifest.json, command.json, command-runtime.json and run.log:
  provenance, exact invocation and runtime record.

Default result directories and generated artifacts are ignored by Git.

## Reuse with future planners

Candidate generation, scoring and simulation are separate:

- Existing collection captures the baseline policy's proposals.
- continuation.evaluate_action_set accepts externally supplied raw action sequences,
  a simulator, a continuation adapter, requested windows, seed and initial history.
  It does not select or score a candidate. Returned arrays retain candidate ordering.
- extended_metrics.window_metrics accepts those physical arrays and an externally
  selected candidate index; predicted scores are optional. Recompute it for another
  scoring method on identical candidates and trajectories, without re-simulation.
- extended_metrics.select_window implements the explicit shortest-window criterion.
- extended_jobs connects the saved baseline data to these APIs and performs fidelity
  checks. Its CLI intentionally supports the saved 16-candidate, eight-second format.

For example, after evaluating one candidate set, call window_metrics again with the
index chosen by a different scorer. Preserve candidate ordering, initial state,
continuation policy and per-state seed. If candidate sequences themselves change,
run evaluate_action_set again. A CLI format for arbitrary external planners is future
integration work; no planner algorithm has been added or changed.

timing_states.py provides bounded prefix-based collection (at most three requests)
for a later, explicitly chosen timing study. Negative offsets reconstruct histories
from actual archived actions and use a documented fresh sampling seed; positive
offsets restore saved baseline RNG and continue normal baseline replanning.
Expected tower counts are checked rather than relabeled. Prefix-history
reconstruction has a unit test, but this collector has not been run end-to-end
with pretrained checkpoints. It is not evidence of an executed focused round.

## Implications for subsequent planner work

The original pilot's higher latent error at taller states remains descriptive;
this small follow-up provides little additional task-ranking evidence. All-tied
outcomes cannot establish goal-objective misalignment or lack of policy capacity.
The standardized continuation also differs from executing the baseline planner
throughout an episode, so these are candidate-set diagnostics, not episode success rates.

Two bounded ideas for a subsequent task are (1) test a score based on predicted
progress across the existing eight-second trajectory, and (2) test a shorter
candidate scoring horizon near placement attempts. Compare both on identical
candidate sets and event-timed states using the reusable evaluator. Neither idea
is implemented or demonstrated to improve performance here.
