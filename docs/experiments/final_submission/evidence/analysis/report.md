# Official validation: sequential planners with updated s4a policy

| Method | Mean peak boxes | Success | Agent seconds | Ratio to A |
|---|---:|---:|---:|---:|
| official_planner_A | 1.1478 | 0.0056 | 154.819 | 1.000 |
| s4a_policy_only | 2.2889 | 0.1811 | 29.418 | 0.190 |
| sequential_released | 2.4344 | 0.2111 | 149.681 | 0.967 |
| sequential_teacher | 2.3878 | 0.1822 | 150.858 | 0.974 |

Confidence intervals are descriptive, unadjusted for selection/multiple comparisons.
Development results are not official 900-episode results.
Published baseline differences are unpaired contextual comparisons.
