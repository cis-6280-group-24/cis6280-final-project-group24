# s4a paired planner screen

| Method | Mean boxes | Four reached | Final success | Agent s/episode |
|---|---:|---:|---:|---:|
| policy_only | 0.000 | 0.0% | 0.0% | 1.3 |
| goal16 | 0.000 | 0.0% | 0.0% | 0.3 |
| goal32 | 0.000 | 0.0% | 0.0% | 0.3 |
| sequential16 | 0.000 | 0.0% | 0.0% | 0.5 |
| elite32 | 0.000 | 0.0% | 0.0% | 0.6 |
| action_mppi | 0.000 | 0.0% | 0.0% | 0.6 |
| noise_mppi | 0.000 | 0.0% | 0.0% | 0.7 |

| Method vs reference | Delta boxes | 95% CI | Win / tie / loss |
|---|---:|---|---|
| goal16 vs policy_only | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| goal32 vs policy_only | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| sequential16 vs policy_only | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| elite32 vs policy_only | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| action_mppi vs policy_only | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| noise_mppi vs policy_only | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| policy_only vs goal16 | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| goal32 vs goal16 | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| sequential16 vs goal16 | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| elite32 vs goal16 | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| action_mppi vs goal16 | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |
| noise_mppi vs goal16 | +0.000 | [+0.000, +0.000] | 0 / 1 / 0 |

Same checkpoint, scene seeds, world model, goals, horizon 1795, noise_scale 0.5 and fp32 policy decoding.
World-model autocast follows main. Agent timing includes GPU work and contention with other workers.
Candidate/rollout budgets differ by method; this is an effectiveness comparison, not equal-compute ranking.
Exploratory screen only: one sampling seed and multiple comparisons. Confirm winners on fresh scenes/seeds.
Oracle-gap analysis is privileged diagnostic analysis, not a deployable planner, and is excluded.
