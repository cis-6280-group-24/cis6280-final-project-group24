# Sequential multi-subgoal planning

`SequentialSubgoalPlanningAgent` in [the shared planner module](../../../sequential.py) subclasses `GoalPlanningAgent`.
The baseline delegates selection to a hook with its original terminal argmin;
its sampling, model prediction, real goal progression and execution are unchanged.
Use Stage 5 `--kind sequential` with the same arguments as `--kind goal`.
No new tuning parameters, weights, privileged inputs, or additional model calls.

## Exact objective

For candidate i, let d_i(t) = ||z_hat_i(t) - g_m||^2, q_m = ||g_m-g_(m-1)||^2.
For m=0, the previous goal is the encoded initial image, exactly as in baseline.
Let t_i be the first predicted step with d_i(t_i) < tau*q_m.
An arrival at the final predicted step qualifies, but has no subsequent progress.
For arriving candidates with a next goal and subsequent steps, define

    P_i = max(0, ||z_hat_i(t_i)-g_(m+1)||^2
                   - min_{t > t_i} ||z_hat_i(t)-g_(m+1)||^2)
          / max(q_(m+1), float32_epsilon)

Otherwise P_i=0. Rank lexicographically by:

1. Predicted arrival (true before false).
2. Larger P_i.
3. Smaller terminal d_i(H).
4. Smaller candidate index (deterministic ties).

If nobody arrives, this is the baseline terminal argmin over valid candidates.
At the final goal P_i=0: arrivals still take priority, then terminal distance.
This rewards reaching at any point; it does not require staying at the current
or next goal. Pre-arrival next-goal progress receives no credit. Different arrival
times matter only through the remaining trajectory, not a separate time bonus.
A zero current-goal gap preserves the baseline strict threshold: no arrival.
A zero next-goal gap uses float32 epsilon only as a numerical denominator floor.

Any nonfinite trajectory or squared distance is excluded. An entirely invalid
batch raises ValueError rather than executing an arbitrary action. With one candidate,
the inherited baseline bypasses model rollout and selects that sole proposal.

Only real observations passed to inherited `goal_index()` advance the actual
index, including its existing while-loop behavior when real goals are satisfied.
Predicted arrival never changes it. An already-satisfied nonfinal goal is handled
by that same real-observation progression before scoring.

## Reproduction

From the repository root with the existing environment and assets:

```bash
python -m unittest tests.test_assignment assignment.training.planning.sarah.experiments.tests
python -m assignment.training.planning.sarah.experiments.studies.sequential_benchmark --out assignment/training/planning/sarah/experiments/results/sequential_subgoals_new
```

The output directory must not exist. The runner hashes the three input files and
records exact Stage 5 commands. It runs one 10-control-step integration smoke per
variant, then five validation scenes per variant with policy seed 0, horizon 1795,
candidates=16, generate=16, execute=1 and tau=.25. Each model prediction spans
8 seconds. Episodes use the unmodified Stage 5 termination conditions; the configured
benchmark horizon is never shortened. One worker uses GPU 0. Failure stops the runner.
It neither downloads nor trains. Generated artifacts stay under ignored results/.

For one variant directly, use the existing Stage 5 command with `--kind sequential`,
`--scenes 5 --horizon 1795 --sample-seeds 0 --workers 1 --gpus 0`, the pretrained
policy and world-model paths, and `--goals dataset/goals/scripted-val300-every80/goals.npz`.

Sequential episode reports add selection_count, selection_changes and arrival_batches.
The change count compares terminal scoring against sequential scoring on the *same
batch at the sequential agent's visited state*, not against the independently evolving
baseline episode. Both planners start with identical scene and policy seeds, but their
observations and subsequent proposals can diverge after different actions.
`agent_s` is Stage 5 wall time inside agent.step (encoding, sampling, rollout, scoring,
and action conversion), not pure scorer compute time; initialization is excluded.

The five-scene comparison is a smoke benchmark, not statistical evidence of improvement.
Peak placed boxes and grasp rate follow existing Stage 5 definitions. Peak performance
can hide later retention failures. Results should be interpreted physically, not solely
through predicted latent distances. See [the results report](SEQUENTIAL_RESULTS.md) for the local run.
