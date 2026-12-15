# Paired candidate-budget benchmark

This package runs the unchanged Stage 5 `GoalPlanningAgent` with 16 or 32 independent diffusion-policy candidates. It adds resumable orchestration, input hashes, GPU telemetry, and offline paired analysis. It does not implement a planner or modify baseline sampling, scoring, execution, or termination.

Run commands from the repository root with the existing environment. No downloads or environment installation are performed by this package.

```bash
python -m unittest assignment.training.planning.sarah.experiments.candidate_budget.test_analysis
python -m assignment.training.planning.sarah.experiments.candidate_budget.preflight --out assignment/training/planning/sarah/experiments/results/candidate_budget_v1
python -m assignment.training.planning.sarah.experiments.candidate_budget.run --out assignment/training/planning/sarah/experiments/results/candidate_budget_v1 --phase smoke --workers 1
python -m assignment.training.planning.sarah.experiments.candidate_budget.run --out assignment/training/planning/sarah/experiments/results/candidate_budget_v1 --workers 1 --max-jobs 2
```

Measure `execution/*-gpu.csv` and `*-runtime.json` before increasing workers. Resume with the same output directory and chosen `--workers`; omit `--max-jobs` to run all remaining episodes. Do not launch two runners against the same directory. Completed records are checked and skipped, never overwritten. Input hashes, baseline source hashes, and Git HEAD must match the original manifest. Use a new directory for any changed protocol or inputs. A process killed during an atomic write may leave a `.tmp` file; inspect it before moving it aside and resuming.

```bash
python -m assignment.training.planning.sarah.experiments.candidate_budget.analyze --out assignment/training/planning/sarah/experiments/results/candidate_budget_v1
```

Final analysis requires exactly 96 valid episodes and 48 complete scene/seed pairs. Every analysis invocation writes a new timestamped directory. It produces the report, paired and summary CSVs, JSON statistics, and five figures as PNG/PDF. Smoke episodes are separate and excluded.

## Fixed protocol

- Current main baseline; 16 validation scenes selected by `scene_split` from seed 100086.
- Policy seeds 0, 2, 3; the original evaluator seeds each episode with `scene_seed + 1_000_000 * policy_seed`.
- Candidate counts 16 and 32; generate=16, execute=1, tau=0.25, n_steps=10, lag=0.
- Prediction horizon 8 seconds; replan every 0.5 seconds; environment horizon 1795 control steps, target 4, terminate_on_ground=false, resolution 128.
- Original environment success/termination rules apply; there is no shortened benchmark horizon.
- Checkpoint paths and SHA256 hashes are recorded in `manifest.json`.

`preflight.py` loads both frozen checkpoints and the visual goals, then compares initial sampler noise and decoded actions for a shared initial context. It does not change the sampler. Matched episode seeds are not a guarantee of identical candidate prefixes or subsequent closed-loop states.

## Metrics and uncertainty

Peak boxes use the evaluator's `max_placed`. Final count is reported separately; neither is a measured stable-retention duration. Grasp success is `grasp_steps > 0`. Planning time uses the existing `agent_s` timer (rounded to 0.1 seconds by the evaluator). It includes encoding, policy sampling, model prediction, and selection, and is affected by concurrent workers. Job wall time includes model/environment initialization; invocation elapsed time accounts for parallel execution.

Paired differences are 32 minus 16. Episode bootstrap resamples the 48 paired differences. Scene-clustered bootstrap resamples 16 scene means, preserving all three seeds in each scene. This is equivalent to resampling balanced scene clusters; unbalanced inputs are rejected. Both use 20,000 resamples and NumPy seed 6280. Standard deviations use ddof=1.

## Sharing and version control

Commit this small package and documentation when ready, not `results/`, checkpoints, datasets, local environments, or symlinks. Generated results are ignored. Share the completed output directory as a separate artifact containing raw JSONs, the manifest, execution logs, analysis CSVs, and plots. The manifest references local checkpoint paths but contains no checkpoint weights or credentials. Existing historical aggregate results are context, not substitutes for paired raw records.

Check saved progress without inference or simulation:

```bash
python -m assignment.training.planning.sarah.experiments.candidate_budget.status --out assignment/training/planning/sarah/experiments/results/candidate_budget_v1
```
