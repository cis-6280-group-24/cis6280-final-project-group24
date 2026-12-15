# s4a paired planner screen

| Method | Mean boxes | Four reached | Final success | Agent s/episode |
|---|---:|---:|---:|---:|
| policy_only | 1.969 | 12.5% | 3.1% | 24.8 |
| goal16 | 2.594 | 28.1% | 21.9% | 98.4 |
| goal32 | 2.250 | 15.6% | 9.4% | 116.2 |
| sequential16 | 2.438 | 18.8% | 12.5% | 101.8 |
| elite32 | 2.375 | 18.8% | 15.6% | 264.8 |
| action_mppi | 0.531 | 0.0% | 0.0% | 344.6 |
| noise_mppi | 2.562 | 34.4% | 25.0% | 461.7 |

| Method vs reference | Delta boxes | 95% CI | Win / tie / loss |
|---|---:|---|---|
| goal16 vs policy_only | +0.625 | [+0.062, +1.188] | 16 / 6 / 10 |
| goal32 vs policy_only | +0.281 | [-0.312, +0.875] | 15 / 7 / 10 |
| sequential16 vs policy_only | +0.469 | [-0.125, +1.031] | 17 / 5 / 10 |
| elite32 vs policy_only | +0.406 | [-0.219, +1.031] | 17 / 5 / 10 |
| action_mppi vs policy_only | -1.438 | [-1.875, -1.000] | 1 / 9 / 22 |
| noise_mppi vs policy_only | +0.594 | [-0.062, +1.250] | 15 / 8 / 9 |
| policy_only vs goal16 | -0.625 | [-1.188, -0.062] | 10 / 6 / 16 |
| goal32 vs goal16 | -0.344 | [-0.875, +0.188] | 8 / 7 / 17 |
| sequential16 vs goal16 | -0.156 | [-0.625, +0.344] | 7 / 15 / 10 |
| elite32 vs goal16 | -0.219 | [-0.594, +0.156] | 7 / 13 / 12 |
| action_mppi vs goal16 | -2.062 | [-2.469, -1.625] | 1 / 2 / 29 |
| noise_mppi vs goal16 | -0.031 | [-0.625, +0.594] | 9 / 13 / 10 |

Same checkpoint, scene seeds, world model, goals, horizon 1795, noise_scale 0.5 and fp32 policy decoding.
World-model autocast follows main. Agent timing includes GPU work and contention with other workers.
Candidate/rollout budgets differ by method; this is an effectiveness comparison, not equal-compute ranking.
Exploratory screen only: one sampling seed and multiple comparisons. Confirm winners on fresh scenes/seeds.
Oracle-gap analysis is privileged diagnostic analysis, not a deployable planner, and is excluded.
