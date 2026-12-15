# Experiment B: matched development ablations; original/sequential x four world models

| Method | Mean peak boxes | Success | Agent seconds | Ratio to A |
|---|---:|---:|---:|---:|
| original_released | 2.4062 | 0.1562 | 143.461 | 0.910 |
| original_scheduled-const50 | 2.2188 | 0.1875 | 142.448 | 0.903 |
| original_self | 2.3438 | 0.2188 | 140.803 | 0.893 |
| original_teacher | 2.3750 | 0.1719 | 144.523 | 0.916 |
| sequential_released | 2.5625 | 0.1875 | 145.292 | 0.921 |
| sequential_scheduled-const50 | 2.4062 | 0.1875 | 149.592 | 0.948 |
| sequential_self | 2.4531 | 0.2031 | 147.925 | 0.938 |
| sequential_teacher | 2.6250 | 0.1719 | 145.941 | 0.925 |
| policy | 2.0781 | 0.1094 | 31.091 | 0.197 |
| A | 1.1250 | 0.0000 | 157.730 | 1.000 |

Confidence intervals are descriptive, unadjusted for selection/multiple comparisons.
Development results are not official 900-episode results.
Published baseline differences are unpaired contextual comparisons.
