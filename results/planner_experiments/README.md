# Planner experiments

Manifest rows EXP-0001 to EXP-0046 (closed loop), EXP-0105 to EXP-0115 and EXP-0133 to EXP-0137 (historical). Everything here is
**preliminary** except the official configurations in [`../README.md`](../README.md). Raw runs and figures are in [`archive/`](archive/).

## S4a policy, planner screen (32 scenes, seed 0; EXP-0005 to 0011)
Same checkpoint, scenes, world model, goals and horizon for every method. Budgets differ by method, so this is an effectiveness comparison, not equal compute.

| Method | Mean peak boxes | Four reached | Final success | Agent s/episode |
|---|---:|---:|---:|---:|
| policy only | 1.969 | 12.5% | 3.1% | 24.8 |
| goal16 (best-of-16) | 2.594 | 28.1% | 21.9% | 98.4 |
| goal32 | 2.250 | 15.6% | 9.4% | 116.2 |
| sequential16 | 2.438 | 18.8% | 12.5% | 101.8 |
| elite-noise (32) | 2.375 | 18.8% | 15.6% | 264.8 |
| action-space MPPI | 0.531 | 0.0% | 0.0% | 344.6 |
| noise MPPI | 2.562 | 34.4% | 25.0% | 461.7 |

Only goal16 vs policy-only had a paired interval excluding zero (+0.625, [+0.062, +1.188]). Action-space MPPI was clearly worse (valid negative result).
Source: [`archive/presentation_evidence/s4a-planners-full-w8/comparison.md`](archive/presentation_evidence/s4a-planners-full-w8/comparison.md).

## 64-scene development run, S4a policy + goal16 + released world model (EXP-0019, seed 0)
Mean peak boxes 2.406, vs 2.078 for policy only on the same 64 scenes: +0.328 [-0.109, +0.750], 30/12/22 wins/ties/losses, 4.54x the agent time.
Vs reference planner A on the same scenes: +1.281 [+0.906, +1.641], 42/15/7, 0.89x compute. Not official; the full 900-episode run of this
configuration was not carried out (sequential was chosen for the official evaluation).

## Historical planner studies on the course policy (teammate-reported, 16 scenes x 3 seeds)
Baseline best-of-16 1.417 vs action-space MPPI 0.938 (negative). 16 vs 32 candidates, seed-0 control: 1.062 vs 1.625. Sequential subgoal scoring
smoke test (5 scenes, seed 0): -0.40 boxes vs baseline (not evidence of improvement; the later S4a runs and official evaluation are the real test).
Sources: `archive/presentation_evidence/key_data/mppi_reported_*.csv`, `sequential_paired.csv`.
