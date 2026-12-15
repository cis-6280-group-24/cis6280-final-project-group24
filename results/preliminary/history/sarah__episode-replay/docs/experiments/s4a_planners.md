# Frozen s4a planner comparison

Integration base: main 8c17e0c (merged policy PR #7).
Sources: sequential scoring from 6cfa6bb; action/noise MPPI from
origin/jilu/planner-tuning; elite refinement from the existing uncommitted
candidate-budget worktree. Original worktrees are untouched.

The baseline is main's s4a policy-only controller at noise_scale=0.5.
All goal-based methods use the same pretrained world model, ordered visual goals,
three-frame policy history, horizon 16, execute 1, ten flow solver steps, lag 0,
and tau 0.25. Policy decoding stays fp32; world-model autocast follows main.
The noise-search implementations scale their decoded initial noise by 0.5,
matching the merged policy sampler. Their search coordinates remain unscaled.
No weights or simulation rules change. No policy_amp option is imported.

Methods: policy-only; goal best-of-16; goal best-of-32; sequential best-of-16;
elite refinement (16 initial + 4 elites x 4 perturbations, sigma .3);
action MPPI (16 policy priors, 2 iterations of 32 perturbations, sigma .3,
decay .5, lambda .1, smoothing 4, beta .1, mean selection, warm start);
noise MPPI (16 initial, 1 iteration of 16 proposals, sigma .5, lambda .1,
min selection including final nominal). Candidate budgets differ, so report
runtime alongside task success; do not describe this as an equal-compute study.
Oracle-gap studies use privileged diagnostics and are not an executable planner.

Protocol: first 32 sorted scenes in the released 300-scene goal file; policy seed
0; horizon 1795; four boxes; 128 px cameras; four worker processes on GPU 0.
This is an exploratory paired screen, not a full B300 or fresh held-out benchmark.
Some scenes overlap earlier development studies. No tuning is performed during
the screen. Bootstrap intervals are unadjusted for multiple comparisons; confirm
any apparent winner on fresh scenes and additional policy seeds.

The runner hashes the checkpoint/world model/goals, records source commit and all
settings, saves every episode to a new output directory, and generates paired
comparisons against both policy-only and goal16. Failed episodes are reported
explicitly and prevent an incomplete leaderboard. Existing results are never
overwritten. No GPU monitoring is performed. Timings include worker contention.

```bash
cd /home/sarah/projects/cis6280-final-project/.worktrees/s4a-planners
/home/sarah/projects/cis6280-final-project/.venv/bin/python -m scripts.run_s4a_planners \
  --out /home/sarah/projects/cis6280-final-project/presentation_evidence/s4a-planners-NEW-RUN
```

Preflight tests: 114 run, 112 passed, 2 CUDA training tests skipped, using CPU for
unit tests and EGL for simulator tests. These include imported planner tests and
nonzero-weight three-frame decoder equivalence at scales 0, 0.5 and 1, lags 0/1.
