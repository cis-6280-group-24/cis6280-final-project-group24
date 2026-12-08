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

## Implemented scoring equations

The displayed equations are high-resolution PNGs for copying into Google Docs.
Editable LaTeX sources are saved alongside them in [equations/](equations/).

For candidate $i$, the frozen world model predicts $H=16$ latent blocks
(8 seconds). Let $g_m$ be the current goal and define

![Current-goal distance and adjacent-goal gap](equations/goal-distances.png)

For $m=0$, $g_{-1}$ is the encoded initial image. The baseline selects

![Baseline terminal-distance selection](equations/baseline-score.png)

Sequential scoring uses the same $\tau=0.25$ and strict arrival threshold:

![Predicted arrival and earliest arrival time](equations/predicted-arrival.png)

When $A_i=1$, a next goal exists, and $t_i^*<H$, normalized progress is

![Normalized positive progress after arrival](equations/sequential-progress.png)

Otherwise $P_i=0$. The selected candidate is the lexicographic minimum

![Lexicographic sequential candidate ranking](equations/sequential-ranking.png)

where $\mathcal V$ excludes nonfinite predicted trajectories or computed squared
distances. An all-invalid batch raises an error. Thus arrival always outranks
non-arrival; progress outranks terminal distance among arriving candidates;
terminal distance and then candidate index break ties. If nobody arrives, the
rule reduces to the baseline terminal argmin over valid candidates. At the final
goal or with arrival only at $H$, progress is zero. A zero current-goal gap admits
no arrival under the strict inequality.

Only observed $z_k$ updates the real goal index through the inherited condition

![Actual observation-based goal progression](equations/observed-goal-progression.png)

with the baseline's existing while-loop and final-index limit. Neither $A_i$ nor
$t_i^*$ advances the actual index. Only the first action block is executed before
replanning; predicted later progress is not a commitment to execute the whole chunk.

## Implementation and validation

The shared planning integration remains in `assignment/training/planning/`:
`agent.py` (terminal-argmin selection hook only), `sequential.py` (new subclass and
pure scorer), and `evaluate.py` (`--kind sequential` and per-episode counters).
Experiment-specific files live under `assignment/training/planning/sarah/experiments/`:
`docs/SEQUENTIAL.md`, this report, `tests/test_sequential_planning.py`,
`tests/__init__.py` (suite registration), and `studies/sequential_benchmark.py`
(bounded runner/offline report). The experiments README links these entry points.
See [the scoring documentation](SEQUENTIAL.md) for the exact objective and commands.
No planner sampling, rollout, execution or real-observation progression changes;
no simulator, dataset, checkpoints or MPPI modifications. No training or downloads.
No commits, pushes, merges or rebases were performed.

49 unit checks: 48 passed, one optional simulator integration test skipped.
All 14 focused synthetic sequential tests passed. A separate six-frame tiny-model
comparison against the committed pre-change baseline produced bit-identical actions
and terminal scores and identical indices, including execute=2 queue behavior.
Both pretrained Stage 5 integration smoke checks (one scene, 10 control steps)
passed, in 6.0 seconds baseline and 5.1 seconds sequential. Those short smoke runs
are excluded from benchmark metrics. All ten benchmark episodes ran 1795 steps.
No evaluation errors occurred. During development, one test fixture initially placed
both candidates inside the final-goal threshold; it was corrected before any evaluation.

Total runner wall time including smoke checks and startup: 1393.17 seconds (23m13s).
Single worker, RTX 5090; existing pretrained policy and world-model checkpoints.
The approximately 0.7-second difference in total agent time is timing noise and
should not be interpreted as a speedup.

## Interpretation: observations versus hypotheses

**Observed:** Mean peak stacking decreased by 0.4 boxes: three scenes worsened,
one improved and one tied. Scene 100069 reached three boxes with sequential
scoring versus one with baseline, so the rule can help in this sample, but the
regressions outweigh that gain. This is a five-scene smoke result, not evidence
of a general improvement or statistically established degradation.

Both planners had a 100% episode-level grasp rate. Failure to ever grasp is
therefore not the distinguishing issue, but this binary metric does not rule out
differences in grasp timing, quality, repeated attempts or retention. Planning
times were virtually identical; the observed regression has no accompanying
compute-cost penalty. No aggregate latent-score improvement was measured.

The 341 disagreements compare scoring rules on the same candidates at states
visited by the sequential planner. They do not establish that the two complete
planners encounter identical states after their actions diverge. Likewise,
predicted arrival in 459/1795 batches does not establish actual visual arrival,
a successful placement or physical support retention. Earlier diagnostics already
showed that latent-goal scores and task outcomes can disagree; they do not prove
the cause of this new regression.

**Leading hypothesis: transient arrival dominates stable progress.** The hard
arrival-first ordering permits the following situation:

| Candidate | Predicted behavior | Ranking consequence |
|---|---|---|
| A | Briefly crosses the current-goal threshold, then moves away | Outranks every non-arriving candidate, even with zero next-goal progress |
| B | Stays very close but never crosses the strict threshold | Cannot beat A, even with a better terminal distance |
| C | Makes stable progress without reaching the threshold | Cannot beat A |

This is a mathematical property of the implemented rule, not an observed
explanation of scene 100038. It could help when a genuine intermediate arrival
is followed by useful placement motion, as might occur in the improved scene.
It could hurt when threshold crossings are transient, visually misleading or
incorrectly predicted. The minimum future next-goal distance also rewards a
single favorable predicted instant without requiring persistence or retention.

Other plausible contributors remain unresolved:

- **Model error:** A predicted arrival or post-arrival improvement may not occur
  when the candidate is executed. Looking for a crossing anywhere in a trajectory
  can favor an optimistic prediction at just one timestep.
- **Objective mismatch:** Even an accurately predicted latent-goal match may
  reward motion that does not improve stacking. Distances do not directly encode
  placement success, support preservation or grasp quality.
- **Replanning effects:** The score rewards progress later in an eight-second
  chunk, but only its first half-second is executed. Repeatedly selecting promising
  future paths need not realize their predicted later progress.
- **Scene dependence and limited sampling:** Geometry, goal sequence and policy
  proposals may make the same objective useful in one scene and harmful in another.
  Five scenes and one policy seed cannot distinguish systematic effects from
  sample-specific variation.

These mechanisms are hypotheses; episode summaries cannot assign a physical cause.

## Recommended focused diagnostic (not yet run)

Do not expand the benchmark on this exact objective yet. First examine scene
100038, which regressed from two boxes to zero:

1. Locate the first scoring disagreement on a reproducible sequential trajectory.
   Record the actual state, observation/action history, goal index, RNG state and
   the identical candidate set. Verify replay against the original run where possible.
2. Plot current- and next-goal distances for the baseline-selected and
   sequential-selected candidates, including the threshold, earliest crossing,
   normalized progress and terminal distances.
3. Determine which lexicographic component decided the winner. Test specifically
   whether a brief threshold crossing overrode a better terminal score; do not
   assume this before examining the trajectories.
4. If an exact matching simulator snapshot and history exist, execute the two
   candidates from that same state with identical evaluation conditions. Check
   actual visual arrival, prediction error and physical placement/retention outcomes.
5. Separate a ranking limitation (accurate predictions but worse task selection)
   from model error (predicted arrival/progress not realized), while allowing both
   or subsequent replanning to contribute. A first disagreement alone may not
   explain the final episode outcome.

The current benchmark saved episode summaries and counters, not intermediate
candidate trajectories or simulator snapshots. Older scene-100038 snapshots
must not be treated as this decision's state without an exact match. Audit saved
artifacts first; if the required state is absent, targeted instrumented replay
would be needed. No such replay or additional evaluation was run for this update.

## Possible conservative score (proposal only)

After the diagnostic, a soft alternative could minimize

![Proposed soft scoring objective (not tested)](equations/proposed-soft-score.png)

with the same post-arrival gating: $P_i=0$ unless the current goal is predicted
to be reached and a subsequent next-goal step exists. A small $\lambda$ retains
terminal current-goal distance as the primary tradeoff rather than making any
crossing an absolute priority. At $\lambda=0$, it recovers baseline scoring over
valid candidates. Positive $\lambda$ still needs validation: it can reward an
incorrect prediction or a transient future match.

Here $P_i$ is normalized but $d_{i,m}(H)$ is raw squared latent distance, so
$\lambda$ has distance units and its effect depends on goal scale. A dimensionless
alternative is

![Proposed normalized soft objective (not tested)](equations/proposed-normalized-score.png)

The positive normalization is constant across candidates at a decision, so
$\lambda=0$ preserves the baseline ordering. Near-zero goal gaps require explicit
inspection before tuning. Neither soft score is implemented or tested here.
Diagnose the divergence first, then test a conservative weight on a small paired
comparison before considering a larger benchmark.

## Saved outputs

All generated files are ignored under
[`../results/sequential_subgoals_v1/`](../results/sequential_subgoals_v1/) relative to this document:

- `report.md`: paired metrics and per-scene table.
- `paired.csv`: paired counts, differences, steps, planning times and disagreement counts.
- `benchmark/*.json`: complete Stage 5 episode reports for both variants.
- `smoke/*.json`: minimal integration smoke reports.
- `manifest.json`: exact commands and SHA256 of policy, world model and goals.
- `unit-tests.log`, `*-goal.log`, `*-sequential.log`: test and evaluation logs.

The runner refuses an existing output directory; use a fresh destination to reproduce.
