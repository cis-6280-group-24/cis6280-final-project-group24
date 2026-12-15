# Failure analysis

Measured findings are separated from proposed explanations. Evidence: [`results/`](../results/README.md).

## Measured
- **Course planner A rarely finishes the task.** 0.56% success, 1.15 mean peak boxes, 0.97 final stacked (900 episodes). 80% of episodes place at least one box,
  29% at least two, 0.7% all four. Grasp rate 98.9%, lifts 89%: failures occur at placing, not grasping.
- **The S4a policy accounts for most of the gain.** Policy only: 2.289 mean boxes, 18.1% success. Adding the sequential planner with the released world model
  adds +0.146 [+0.044, +0.248] boxes on the same 900 episodes at 5.1x the compute of policy only.
- **Peak vs final count.** Selected configuration: 2.434 peak but 1.981 final stable stack. Boxes are placed and then lost; peak count overstates what survives.
- **Ground falls rise with the S4a policy.** Falls: A 2.1% of episodes, S4a policy 8.0%, sequential + released 5.4%, sequential + teacher 5.8%. In policy-only
  episodes with zero boxes placed, 30% had a fall (26/88) vs 1% for A (2/176); the S4a policy also spends about twice as many steps with a box lifted (443 vs 237 per episode).
- **World-model choice is not resolved.** Released vs teacher: +0.047 [-0.050, +0.141]. The 64-scene development runs ranked teacher first for sequential
  (2.625 vs 2.563) while the 900-episode run ranked released first, consistent with noise at small sample size.
- **Planners that were worse than no planning or the baseline (valid negative results):** action-space MPPI (0.53 vs 1.97 policy-only on 32 scenes; 0.94 vs 1.42 on the course policy), goal32 vs goal16 (-0.34 on 32 scenes, interval includes 0).
- **Cross-machine numbers differ.** Published/teammate numbers (course planner 1.41; PR #7 S4a seed 0: 2.73) were produced on other machines; our local measurements on one RTX 5090 are A: 1.148 and S4a seed 0: 2.297.
  We report them separately and base conclusions on same-machine comparisons. The raw PR evaluation JSONs are unavailable, so only summary numbers can be compared.

## Proposed explanations (not tested)
- Differences in hardware and execution environment (GPU, torch/CUDA, rendering numerics compounding in closed loop) could explain the lower absolute local scores. This has not been experimentally established.
- Higher ground-fall rates for the S4a policy may reflect more time spent carrying boxes and more placement attempts; the world-model ranking may filter some risky candidates. Neither was isolated experimentally.
- Dropping a box early ends many S4a episodes with zero placements; a recovery behaviour was not implemented.

## Technical failures (not performance results)
EXP-0132 (`failure-20261213T082959.json`) is a crashed run with missing launch provenance. The first integrated test run failed 12 of 206 tests because simulator hand assets were
missing in the new checkout (setup issue, fixed before the passing rerun); see [`results/verification/test_logs/`](../results/verification/test_logs/).
