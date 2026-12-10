# Artifact schema: stack-diagnostics-v1

All arrays are NumPy archives loaded with `allow_pickle=False`. JSON never writes
NaN or Infinity: undefined scalar metrics are JSON null / blank CSV cells.
Every stored proposal and latent is float32; simulator integration state is float64.

Notation: N candidates, H future blocks, D encoder features, C world-model context,
P policy context, T past control steps, O objects (currently four).
One block contains STRIDE=5 raw 25-dimensional actions (0.5 seconds).

## manifest.json

- `schema`: schema version.
- `config`: checkpoint/goal absolute paths and SHA256 hashes, inference device,
  `software_fixture` marker, baseline planner kwargs, task config, requested heights,
  per-scene/seed/height quota, and block spacing.
- `provenance`: Git HEAD, exact Python source/asset hashes and NumPy/PyTorch/MuJoCo
  versions. Source hashes also capture uncommitted changes; Git HEAD alone is insufficient.

## episodes/s{scene}-r{sample_seed}.json

Completion marker with episode identifier, scene, policy sample seed, saved state
IDs, counts per requested height, and number of executed control steps. A marker
is reusable only when its referenced state archives exist.

## states/s{scene}-r{sample_seed}-t{step}.npz

| Key | Shape/type | Meaning |
|---|---|---|
| metadata | scalar Unicode JSON | Schema, state ID, scene, policy seed, derived episode seed, control timestep, current initial count/height, active subgoal index, baseline choice, task/planner config and artifact identities |
| integration | (MuJoCo stateSize,) float64 | Full mjSTATE_INTEGRATION; replay equality target |
| frame | (128,256,3) uint8 | Current front/side tiled RGB |
| observation_history | (max available C/P,128,256,3) uint8 | Recent block-boundary RGB frames |
| prefix_actions | (T,25) float32 | Every raw action since deterministic scene reset |
| context | (C,D) float32 | Unnormalized observed encoder latents, ending at current frame |
| past | (C-1,125) float32 | Executed normalized blocks linking context observations |
| chunks | (N,H,125) float32 | Original policy proposals, before raw-action clipping |
| raw | (N,H,5,25) float32 | Denormalized and clipped candidate actions |
| goal | (D,) float32 | Active subgoal encoding, unchanged throughout the oracle rollout |
| policy_context | (P,D) float32 | Normalized, padded context actually passed to policy.sample |
| sampler_state | (generator state size,) uint8 | Torch generator bytes immediately before sampling |
| action_mean, action_std | (125,) float32 | Baseline action normalization statistics |
| baseline_goal_distances | (N,) float32, or empty if N=1 | Baseline's predicted final squared L2 goal distances |

Episode seed is `scene + 1_000_000 * sample_seed`, matching baseline evaluation.
Archive filenames identify a decision before the block at control timestep T.
Collection requires full world-model context. T=10 is the earliest state for C=3.

## evaluated/{state_id}.json

Contains `schema`, input `state_sha256`, `replay_order_verified`, a `state`
record, and a `candidates` list. Only completed state comparisons appear here.
Unresolved failure records exclude that state from reporting, including if a later
requested verification failed after an earlier unverified run.

### State record / states.csv

- Identification: `id, scene, sample_seed, step, goal_index, initial_count,
  horizon_blocks, candidates`.
- Choices: `model_index, goal_oracle_index, task_oracle_index` (zero-based).
- Tie sets: `model_ties, goal_oracle_ties, task_oracle_ties` (JSON arrays in CSV).
  `model_goal_oracle_overlap, model_task_oracle_overlap` indicate whether any
  numerically tied predicted optimum is also an oracle optimum; this distinguishes
  an arbitrary choice inside a model tie from a strict ranking reversal.
- Agreement: `goal_agreement, task_agreement`; `goal_oracles_share_task_best`
  indicates a nonempty intersection of the two tied optimum sets.
- Goal scores: `selected_goal_distance, oracle_goal_distance, goal_regret`,
  all in squared L2 **sum** units; regret = selected minus minimum.
- Task scores: `selected_task_count, oracle_task_count, task_regret` in boxes;
  regret = maximum final count minus model-selected final count.
  `goal_selected_task_count` is the canonical goal-oracle choice's final count;
  inspect its tie set before interpreting this one canonical choice.
- Availability: `improving_count, improving_fraction, any_improvement` relative
  to the initial **current** tower count.
- Prediction: `final_mse` averages features and candidates at the final step;
  `mean_mse` also averages all future blocks; `mse_by_step` contains H values.
- `ranking_correlation`: Spearman correlation with numerical average ranks;
  null if either ranking is constant or fewer than two candidates exist.

### Candidate records / candidates.csv

`state_id, scene, initial_count, candidate` identify the sample.
`predicted_goal_distance, actual_goal_distance` are final squared L2 sums.
`predicted_rank, actual_rank` use zero-based average ranks.
`final_mse, mean_mse, mse_by_step` have the analogous per-candidate meanings.

Physical fields:
`final_count, maximum_count, minimum_count, count_loss, final_height_m,
maximum_height_m, improves, final_initial_members_retained,
minimum_initial_members_retained`.
Maxima/minima include the initial observation and every control step.
`count_loss` indicates any count below the initial count, not verified collapse.
Retention is membership in the current largest connected tower.

## traces/{state_id}.npz

| Key | Shape | Meaning |
|---|---|---|
| predicted, actual | (N,H,D) float32 | Predicted/observed latent after each completed block |
| counts | (N,5H+1) int16 | Current connected-tower count at initial and each control step |
| heights | (N,5H+1) float64 | Existing tower metric's height in meters |
| retained | (N,5H+1) int16 | Initial tower members still in current largest tower |

There is no initial observation in the latent arrays: latent index b corresponds
to physical trace index 5*(b+1). State archives retain the initial latent/frame.

## summary.json, report.md, plots/

`groups` keys are `h{H}-stack{initial_count}`. Each group contains H, initial
count, number of states, and `metrics`. Each metric contains:

- `mean`: mean of per-scene means (all policy seeds in that scene are clustered);
- `sd`: sample SD between per-scene means, null for fewer than two scenes;
- `ci95`: scene-bootstrap percentile interval, null for fewer than two scenes;
- `scenes`: number of scenes with defined values for that metric.

Coverage includes `collected, evaluated, pending, failed`.
Six plot filenames are prefixed by horizon so different horizons cannot be
silently placed on one height comparison.

## failures/{state_id}.json

State ID, input SHA256, and exception traceback. A failed candidate invalidates
the whole comparison; no failed candidate is silently dropped to favor an oracle.
Successful retry removes its previous failure record.
