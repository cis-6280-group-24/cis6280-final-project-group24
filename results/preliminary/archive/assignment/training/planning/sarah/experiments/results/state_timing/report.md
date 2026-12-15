# Final state-timing diagnostic

**Selected practical window: 16 seconds.**
This choice concerns task evaluation only; world-model prediction remains eight seconds.

Four new states were selected 1.0-1.4 seconds before a recorded hands-free connected-tower count increase. Each manipulated box was already supported by the tower while still in hand contact. These are retrospective late placement/release observations, not automatically detected generic attempts. The four original early-state evaluations were reused without resimulation.

## Selection evidence

| Scene / seed | Step | Initial boxes | Existing phase label | Seconds before release/count increase | Horizontal distance (cm) | Post-transition observations |
|---|---:|---:|---|---:|---:|---:|
| 100035 / 0 | 610 | 1 | placing | 1.1 | 0.45 | 5 |
| 100035 / 2 | 1100 | 2 | touch | 1.0 | 0.88 | 1 |
| 100038 / 0 | 630 | 1 | placing | 1.4 | 1.88 | 2 |
| 100038 / 2 | 680 | 1 | touch | 1.2 | 2.02 | 4 |

The existing simulator labels two states placing and two touch. We retain those labels: touch does not establish a multi-finger grasp. Selection additionally checks an existing tower, hand contact on the newly joining object, horizontal distance <=12 cm, and bottom-to-tower-top distance within 15 cm. Observed distances were much smaller (see selection.json). Three prefixes end before five observations after release, so their transition persistence is right-censored; this is not a terminal stability claim.

## Window comparison

| Cohort | Seconds | Distinguishable states | States with improvement | Failure-only distinct states | Improving candidates | Decreasing candidates | Informative oracle agreement | Mean task regret | Changed pair relations vs 8s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | 8 | 1/4 | 0/4 | 1/4 | 0.0% | 1.6% | 100.0% | 0.000 | 0.0% |
| early | 16 | 1/4 | 0/4 | 1/4 | 0.0% | 1.6% | 100.0% | 0.000 | 0.0% |
| early | 24 | 1/4 | 0/4 | 1/4 | 0.0% | 1.6% | 100.0% | 0.000 | 0.0% |
| pre_release | 8 | 1/4 | 4/4 | 0/4 | 95.3% | 1.6% | 100.0% | 0.000 | 0.0% |
| pre_release | 16 | 2/4 | 4/4 | 0/4 | 93.8% | 3.1% | 100.0% | 0.000 | 3.5% |
| pre_release | 24 | 3/4 | 4/4 | 0/4 | 90.6% | 4.7% | 66.7% | 0.250 | 9.4% |

Shortest window meeting the 50% heuristic among new states: **16.0** seconds.
Any-outcome differentiation and successful count increases are reported separately. Failure-only means distinct final counts without any candidate above the initial count; it does not prove physical collapse. Member retention and transient loss are separate CSV fields. All-tied states are excluded from informative oracle agreement.

## Eight-second model diagnostics

| Cohort | Mean final latent MSE | Mean MSE across prediction horizon | Goal-oracle agreement | Mean goal regret | Mean goal rank correlation |
|---|---:|---:|---:|---:|---:|
| early | 0.009214 | 0.010140 | 25.0% | 1.2040 | 0.9544 |
| pre_release | 0.019188 | 0.015553 | 50.0% | 2.4178 | 0.9434 |


## Interpretation

New states had 95.3% improving candidates at 8s versus 0% in the reused early set. At 24s this was 90.6%. Every new state had an improving candidate at each window. State timing therefore changed the observed availability of progress in these selected examples. This does not identify a primary cause or establish a general policy success rate.

Longer windows mainly reveal whether the initial count gain is retained. Compared with each candidate at 8s, at 16s 2 candidates have lower counts and 0 have higher counts; at 24s the numbers are 4 lower and 0 higher. The extra discrimination concerns delayed losses under continuation, not newly discovered additional placements. None of the new states is failure-only: successful count gains and failures coexist in informative sets.

The baseline selection is task-optimal in all four new states at 8s and 16s, but extensive ties limit what that demonstrates. At 24s the selected candidate in s100038-r0-t00630-timing ends at one box while the best candidates retain two (one-box regret; 0.25 averaged over four states). Its eight-second goal-oracle agreement was exact, so this delayed loss is not itself evidence of an eight-second prediction-ranking error. Eight-second goal ranks correlate strongly with actual goal distance, while task ranking remains coarse and continuation-dependent.

For future planner evaluation, 16s is a practical small-sample task-outcome window for these states. Eight seconds already detects release-related progress; 16s adds retention discrimination. The evidence points to both state timing and delayed losses affecting diagnostic usefulness, with coarse count ties still limiting scoring comparisons. No planner development is performed here.

## Validation and protocol

The real pretrained checkpoints are identified in audit.json and collection/evaluation manifests. The obsolete world-model path embedded in the policy is explicitly overridden. Independent audit checks exact regenerated diffusion samples, real image encodings, policy context, preceding action blocks, clipping/normalization and world-model scores. All four source endpoints and all newly saved states passed exact physics/RGB replay. A two-candidate smoke test at 8/8.5s repeated candidates in reverse order before the full run. The simulator/alignment/selection test suite passed 24 tests.

The unchanged baseline generates 16 candidates once per new state. They span 16 five-action blocks (8 seconds); the world model predicts only those blocks. Each candidate then continues to 24s using the same pretrained LatentPolicyAgent, replanning every 0.5s, with the existing common per-state continuation seed. Windows share trajectories. New candidate sampling uses the existing deterministic diagnostic seed scheme (root seed 20261113); historical early candidates retain their original episode RNG state. Thus sampler settings match, but this is not a paired identical-noise intervention.

## Limitations and stopping rule

This is a descriptive comparison of four selected states per cohort. The new set has three one-box states and one two-box state, across only two scenes; the early set has two one-box, one two-box and one three-box state across three scenes. States were selected using hindsight from observed successful count transitions. Scene, stack height, sampling realization and phase are confounded. Differences do not establish causation. Final connected-tower count is coarse and excludes hand-contact objects; a count gain here can reflect releasing an already-supported box. Neither count gain nor the source transition proves settled terminal success.

Do not infer policy capacity or objective misalignment solely from tied outcomes or goal regret. The selected-versus-average candidate advantage is descriptive, not a deployed episode success rate. No planner improvement, training, extra scenes, >24s rollout, commit or push follows this run.

## Runtime, errors and files

- audit-runtime: 3.107s, exit 0.
- collect-runtime: 210.691s, exit 0.
- evaluation-runtime: 567.321s, exit 0.
- report-runtime: 0.364s, exit 0.
- scan-resume-runtime: 11.524s, exit 0.
- scan-runtime: 10.798s, exit 1.
- smoke-runtime: 26.636s, exit 0.
- tests-runtime: 13.095s, exit 0.

The initial scan stopped when an archive could not support five post-transition observations. The selector was updated to expose right-censoring, tested, then resumed using the completed scan cache. This collection limitation was not an evaluation failure.

Files: states.csv, candidates.csv, comparison.csv, summary.json, selection.json, audit.json, plots/cohort-informativeness.png, scan/ (privileged timing evidence), collected/ (new states), smoke/ and evaluation/ (raw candidate traces, manifests and reports). Exact commands are stored in *-command.json and reproduced in STATE_TIMING.md. All generated output stays Git-ignored.

## Per-state outcomes

| Cohort / state | Seconds | Final count: number of candidates | Selected / best count | Task regret | Initial-member loss |
|---|---:|---|---|---:|---:|
| early / s100035-r0-t00250 | 8 | 1: 16 | 1 / 1 | 0 | 0.0% |
| early / s100035-r0-t00250 | 16 | 1: 16 | 1 / 1 | 0 | 0.0% |
| early / s100035-r0-t00250 | 24 | 1: 16 | 1 / 1 | 0 | 0.0% |
| early / s100035-r2-t01110 | 8 | 2: 1, 3: 15 | 3 / 3 | 0 | 6.2% |
| early / s100035-r2-t01110 | 16 | 1: 1, 3: 15 | 3 / 3 | 0 | 6.2% |
| early / s100035-r2-t01110 | 24 | 1: 1, 3: 15 | 3 / 3 | 0 | 6.2% |
| early / s100038-r0-t00645 | 8 | 2: 16 | 2 / 2 | 0 | 0.0% |
| early / s100038-r0-t00645 | 16 | 2: 16 | 2 / 2 | 0 | 0.0% |
| early / s100038-r0-t00645 | 24 | 2: 16 | 2 / 2 | 0 | 0.0% |
| early / s100057-r0-t00255 | 8 | 1: 16 | 1 / 1 | 0 | 0.0% |
| early / s100057-r0-t00255 | 16 | 1: 16 | 1 / 1 | 0 | 0.0% |
| early / s100057-r0-t00255 | 24 | 1: 16 | 1 / 1 | 0 | 0.0% |
| pre_release / s100035-r0-t00610-timing | 8 | 2: 16 | 2 / 2 | 0 | 0.0% |
| pre_release / s100035-r0-t00610-timing | 16 | 2: 16 | 2 / 2 | 0 | 0.0% |
| pre_release / s100035-r0-t00610-timing | 24 | 2: 16 | 2 / 2 | 0 | 0.0% |
| pre_release / s100035-r2-t01100-timing | 8 | 0: 1, 2: 2, 3: 13 | 3 / 3 | 0 | 6.2% |
| pre_release / s100035-r2-t01100-timing | 16 | 0: 2, 2: 1, 3: 13 | 3 / 3 | 0 | 12.5% |
| pre_release / s100035-r2-t01100-timing | 24 | 0: 1, 1: 1, 2: 1, 3: 13 | 3 / 3 | 0 | 12.5% |
| pre_release / s100038-r0-t00630-timing | 8 | 2: 16 | 2 / 2 | 0 | 0.0% |
| pre_release / s100038-r0-t00630-timing | 16 | 1: 1, 2: 15 | 2 / 2 | 0 | 0.0% |
| pre_release / s100038-r0-t00630-timing | 24 | 0: 1, 1: 1, 2: 14 | 1 / 2 | 1 | 6.2% |
| pre_release / s100038-r2-t00680-timing | 8 | 2: 16 | 2 / 2 | 0 | 0.0% |
| pre_release / s100038-r2-t00680-timing | 16 | 2: 16 | 2 / 2 | 0 | 0.0% |
| pre_release / s100038-r2-t00680-timing | 24 | 1: 1, 2: 15 | 2 / 2 | 0 | 6.2% |
