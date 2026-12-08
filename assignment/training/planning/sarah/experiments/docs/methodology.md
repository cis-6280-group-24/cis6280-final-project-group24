# Methodology and extension points

## Distinguish the horizons

An action block contains five control steps (0.5 seconds). The substantive world-model
diagnostics predict 16 blocks (8 seconds). Saved predicted and actual latent index k
both refer to the observation after block k, not the initial frame.

Candidate execution is open-loop for the entire original eight-second sequence.
Extended evaluations then use the unchanged LatentPolicyAgent, executing one block
and observing again every 0.5 seconds. This is policy-only continuation, not goal
scoring with the world model. The paired study separately uses GoalPlanningAgent
for genuine closed-loop world-model replanning.

Task count is the largest supported, connected, hands-free tower in the goal zone.
Hand contact can remove an otherwise supported object from this count.
Report count, initial-member retention, support, hand contact and object motion
separately. A count loss is not automatically a physical fall.

## Data flow

```mermaid
flowchart TD
  C[Baseline collection: states and 16 candidates] --> P[Eight-second predictions and independent simulator traces]
  P --> W[Nested 8/16/24s windows]
  C --> T[Validated release-phase state selection]
  T --> W
  W --> S[Offline trajectory-score comparison]
  S --> F[Offline failure timeline]
  F --> R[Paired continuation with physical logging]
```

Candidate set identity is state ID plus source_candidate index, checked against
the saved ordering and state hash. Goal distances are sums of squared latent
differences; MSE averages features. Task regret is best observed final count minus
the selected candidate's final count. All-tied task states are uninformative even
when tie-aware agreement is 100%.

See [schema](SCHEMA.md) for detailed original arrays. Extended traces store actual
eight-second latents plus count/height/retention at every control step to 24s.
Recovered predictions are separately stored under trajectory_scoring/predictions.
Full physical object/contact logging is available for the paired continuation;
it is not retroactively present in every older candidate trace.

## Compare future variants

- Scoring-only change: reuse identical candidates, predictions and simulator outcomes.
- World-model change: predict the same saved actions; reuse their actual trajectories.
  Re-encode observations/goals consistently if the representation changes. Raw MSE
  across different latent spaces is not directly comparable.
- Candidate-policy change: newly generated sequences need their own simulator outcomes.
- Closed-loop planner change: offline score gains do not establish episode gains;
  use a separately authorized paired evaluation.

`core.continuation.evaluate_action_set` accepts raw candidates and a controller;
it does not choose candidates. `core.extended_metrics.window_metrics` accepts
physical traces and an external selected index. The framework therefore separates
generation, selection and simulator evaluation. Existing CLI studies deliberately
retain their small historical profiles.

Record new model identities, seed protocol, candidate IDs, selected scores and
versions in a fresh output directory. Keep baseline code unchanged when implementing
an experimental adapter. Do not pool different candidate counts or horizons silently.
