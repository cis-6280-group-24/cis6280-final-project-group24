# MPPI planner experiment: report

**Result: MPPI is significantly *worse* than the baseline planner.** It stacks 0.48 fewer boxes per episode on held-out scenes (95% CI [−0.81, −0.15]). The compute-matched control, which spends the same extra time on more policy samples, looked clearly *better* on the one seed where it was run. That is the direction to pursue next.

Run 2026-11-12, 00:30–07:06, on the RTX 4060 Laptop (env `wmgym`, bf16). Code commit `519abf3` on `jilu/planner-tuning`

---

## 1. What was built

| File | Change |
|---|---|
| `assignment/training/planning/agent.py` | New `MPPIPlanningAgent(GoalPlanningAgent)`. The baseline classes are untouched. |
| `assignment/training/planning/evaluate.py` | `--kind mppi` (`GOAL_KINDS = ('goal', 'mppi')`) |
| `tests/test_mppi.py` | 8 CPU tests on a toy linear world model. The full suite passes: 63/63. |
| `scripts/compare_evals.py` | Paired comparison of evaluate reports: table, bootstrap CI, win/tie/loss, time ratio |

**How MPPI works here:**
- It optimizes the normalized 16-block action chunk.
- It starts from the 16 policy samples plus the warm-started previous plan.
- Each of 2 iterations draws 32 temporally smoothed Gaussian perturbations (σ 0.3, decayed by 0.5 per iteration), clamps them to the valid action range, and scores every candidate with the world-model rollout. The nominal chunk becomes the softmax(−cost/λ)-weighted mean.
- The cost is ‖ẑ_H − g_m‖² divided by the subgoal gap, plus β·(distance to the nearest policy sample).
- It then executes 1 block and replans.
- Every hyperparameter is a `--configs` key.

## 2. Final result: held-out confirmation

These are 16 val scenes the tuning never touched (seeds from 100086) × policy seeds 0, 2, 3 = **48 paired episodes**.

| Method | ≥1 | ≥2 | ≥3 | 4 | Grasp | **Mean boxes** | Planning s/episode |
|---|---|---|---|---|---|---|---|
| Baseline `GoalPlanningAgent` (16 candidates) | 87.5% | 39.6% | 12.5% | 2.1% | 97.9% | **1.417** | 207 |
| MPPI (defaults) | 72.9% | 18.8% | 2.1% | 0.0% | 93.8% | **0.938** | 356 |

| vs baseline | Mean diff | 95% bootstrap CI | Win / tie / loss | Time |
|---|---|---|---|---|
| MPPI | **−0.479** | **[−0.812, −0.146]** | 11 / 12 / 25 | 1.72× |

**Compute-matched control.** This is the baseline with 32 candidates: the same extra planning time as MPPI, spent on more policy samples instead. It was run on seed 0 only (16 episodes):

| vs baseline (seed 0) | Mean boxes | Mean diff | 95% CI | W / T / L | Time |
|---|---|---|---|---|---|
| MPPI | 0.875 vs 1.062 | −0.19 | [−0.69, +0.31] | 5 / 5 / 6 | 1.71× |
| **Baseline, candidates = 32** | **1.625** vs 1.062 | **+0.56** | **[+0.13, +1.00]** | 10 / 3 / 3 | 1.75× |

Sanity check: the local baseline's 1.417 is close to the README's 1.41, which was measured on 300 scenes × 3 seeds. The setup reproduces the reference.

## 3. Why MPPI fails (diagnosis from the data)

| Per episode, 48 each | Baseline | MPPI |
|---|---|---|
| Episodes with 0 boxes | 6 | **13** |
| Episodes with a box falling to the ground | 0 | **5** |
| Fraction of subgoals advanced past | 0.34–0.44 | **0.60–0.69** |

MPPI makes the *real* camera frames match the subgoal images **more** closely (it advances through far more subgoals), yet it stacks **fewer** boxes. That is the signature of **cost hacking**:
- The latent distance to a subgoal is dominated by what the wrist cameras see of the hand and arm pose. The boxes' state counts for less.
- Free-form optimization finds chunks that reproduce the subgoal *view* without completing the grasp or place, and boxes get dropped.
- The world model was finetuned on the policy's own chunks. Perturbed chunks are also off that distribution, so its predictions there are less reliable.

Picking among **unmodified policy samples** keeps every action physically sensible. That explains why more samples helped and optimizing away from them hurt.

Phase 1 pointed the same way on the 8 dev scenes:
- The more aggressive the selection, the worse the outcome: `select=best` 1.00 and 2 zero-box episodes; defaults 1.125; baseline 1.25.
- Replanning every 2 blocks (`execute=2`) was clearly worse: −0.50 [−0.88, −0.13].
- Staying closer to the policy (σ 0.1, β 1.0) didn't rescue it: 1.00, with three 0-box episodes.

**So what failed: MPPI, or this version of it?** This version. The claim is limited to MPPI with Gaussian perturbations applied directly to the actions, scored by the final-frame latent distance to the subgoal, with this world model. The cause is not MPPI's update rule. It is (1) off-distribution candidates that the world model judges too optimistically, and (2) a cost that rewards matching the subgoal *view* rather than the box state. Any optimizer faces both. CEM in action space keeps only the top-scoring candidates, much like the greedy `select=best` variant (the worst on dev), so it would most likely fail the same way. More tuning (σ, λ, iterations) only changes how hard we optimize the same flawed objective.

The pose-matching explanation is an inference from the subgoal-vs-boxes numbers. To prove it, compare the world model's prediction error for perturbed vs policy chunks from the same simulator state, reusing the Stage 4 tool `data/collect_onpolicy.py`.

## 4. Deviations from the approved plan

- **Throughput:** the GPU is the bottleneck, and parallel workers give no speed-up (8 workers = the same throughput as 1). The baseline takes ~1.9 min per episode and MPPI ~3.2 min, so the planned ≥50 scenes × 3 seeds per method would have needed ~12 h.
  - Re-sized to 8 dev scenes and 16 scenes × 3 seeds for confirmation.
  - The 48 paired episodes were still enough to make the MPPI result significant.
- **Compute control:** `candidates=64` costs ~3× MPPI's time because policy sampling dominates. It was replaced by the compute-matched `candidates=32`, which fit only for seed 0.
- **Phase 1 sweep:** 4 configs instead of a full one-factor sweep. With 8 episodes per config, finer tuning would have been noise. The Phase 2 config was chosen by a rule written into the log *before* the last dev result.


## 5. Recommended next steps

1. **Confirm "more candidates" properly.** Run `candidates=32` for seeds 2 and 3 on the same 16 held-out scenes (~1.7 h), then compare against the existing baseline JSONs:
   ```bash
   runs/mppi/run_eval.sh phase2 goal '{"candidates":32,"generate":16,"execute":1,"tau":0.25}' 100086 16 "2 3"
   ```
   If that holds, try `candidates=24/48` to map the compute-vs-boxes curve.
2. **Make planning cheaper so more candidates fit.** Policy sampling is 80% of planning time: it runs in fp32 with 10 solver steps. Running it under the autocast the world model already uses, or with fewer `n_steps`, could make 32+ candidates cost what 16 cost now. Check that quality is unchanged on the same scenes.
3. **MPPI v2: optimize the policy's input noise, not the actions.** `DFPolicy.sample` maps Gaussian noise to a chunk with a deterministic ODE. Running MPPI (or CEM, which is nearly equivalent here) over that noise keeps every candidate a real policy output, so it stays on the world model's training distribution. It's about 30 lines in the agent and needs no training-code changes. Keep total candidates ≈ 32 so compute matches the control.
4. **Cheap cost changes (config only):** `w_traj` (score the whole predicted trajectory) and `w_next` (look ahead to the next subgoal). Neither has been tested yet.
5. **Skip CEM in action space:** it has the same failure mode, made greedier.
6. The full 300 × 3 benchmark for any winner takes ~29 h for the baseline alone on this laptop. That's only realistic on Colab or a bigger GPU.
