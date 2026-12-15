Source: https://github.com/cis-6280-group-24/cis6280-final-project-group24/pull/7
Retrieved December 14, 2026. Teammate-reported results; raw JSONs not included in PR.

## Summary

This PR implements three policy improvements (*Four-Box Stacking with Policy Learning and Scene Modeling*)and adds the training tools :
- lower sampling noise at inference (`noise_scale`)
- 3 frames of history as policy input
- fine-tuning on successful demos only

The encoder and world model are unchanged (frozen). Everything trains locally on an 8 GB laptop GPU from the derived latents.

**Result on the official 300-scene benchmark (B300, policy only, no planner):**

| Policy | Mean boxes | 4 boxes reached | Success at end |
|---|---|---|---|
| Official c1, official settings (noise 1.0) | 1.25 | 1.7% | 1.0% |
| **New policy `s4a` 10k, noise 0.5** | **2.73** | **39.7%** | **32.7%** |

Difference **+1.48 boxes, 95% CI [+1.30, +1.67]**, better in 219 scenes and worse in 34 (300 paired episodes). The training changes alone add +0.89 [+0.71, +1.06] at equal inference settings.

These results were confirmed in three steps: selection on 32 dev scenes, then confirmation on 64 fresh scenes that were never used for any choice, then the 300-scene benchmark. Dev numbers overstated the absolute score (3.03 → 2.64 → 2.73) but every main gain held up.

Branch `jilu/policy-training-clean`, 3 commits on top of `main` (after the revert in `86e0059`). This replaces #6: it carries only the policy work, without the MPPI planner experiments.

## Type of Change
- [ ] Planner improvement
- [ ] World model training / fine-tuning
- [ ] Data collection or preprocessing
- [x] Evaluation / experiments
- [ ] Bug fix
- [ ] Documentation / setup

Also: **policy training** (not listed in the template).

## Changes Made

**`noise_scale` option (`e48375e`)** (`policy.py`, `planning/agent.py`)
- `DFPolicy.sample(..., noise_scale=1.)` scales the start noise of the flow sampler.
- `LatentPolicyAgent` and `GoalPlanningAgent` sample through one helper, `_policy_sample`, so the option works for both. `LatentPolicyAgent` takes it from the eval config, e.g. `{"generate":16,"execute":1,"noise_scale":0.5}`.
- The default of 1.0 is bit-identical to the old behaviour.

**Memory-efficient data loader (`989f75d`, new `training/policy_data.py`)**
- `LatentStore` packs only the selected episodes (σ ≤ 0.04: 2.5 GB) into pinned CPU memory.
- `LatentSampler` draws batches. With one group it returns exactly what `LatentData` returns (tested).
- It supports weighted groups and extra data sources (for self-imitation later).
- A background prefetcher keeps data wait at 0, so batch 1024 fits in 8 GB.

**`train_policy.py` (`989f75d`)**
- `--init` from a checkpoint, including going from 1 to 3 context frames. The position embedding is copied into the 3 frame slots, and a fixed attention bias of −log 3 on the observation keys (`PolicyConfig.obs_logit_bias`) makes the 3-frame model reproduce the 1-frame model exactly on repeated frames (tested to < 1e-5). Without the bias, val loss jumps from 0.234 to 0.31 at step 0.
- Resumable training (`--resume`, `--stop-at`). Resume gives the same weights as an uninterrupted run (tested).
- Milestone checkpoints (`--save-steps`) and rotation (`--keep-last`).
- Data selection: `--success-only` (demos that placed 4 boxes: 3,652 of 9,650), `--success-weight`, `--extra-data`.
- Logging: step-0 eval, val loss on successful val demos, throughput, GPU memory/temperature/power, disk use.

**`scripts/compare_evals.py` (`1262334`)**
- Pairs two evaluate reports on (scene, sample seed) and prints mean boxes, a 95% paired bootstrap CI of the difference and win/tie/loss. All numbers in this PR come from it.

## Testing

**Tests run:**
- [x] Unit tests: `python -m unittest discover tests` → 67/68 pass on this branch. New: `test_noise_scale.py`, `test_policy_data.py`. The one failure is the collector CLI test (`test_all_errors_are_bounded_and_resume_does_not_repeat`), which is flaky on timeout in the full suite and passes alone; it is unrelated to this PR.
- [x] Simulation / evaluation: policy-only rollouts, sample seed 0, on three disjoint scene sets (below).
- [ ] Not tested

**Training runs.** All use batch 1024, AdamW, cosine schedule, EMA weights, σ ≤ 0.04 demos, seed 0. Throughput 2.6 steps/s on an RTX 4060 Laptop.

| Run | What | Steps |
|---|---|---|
| c3a | 3 frames, init from official c1 + bias | 30k (3.3 h) |
| c1ctl | 1 frame, same recipe (control: "is it just more training?") | 10k |
| **s4a** | from c3a 30k, **successful demos only** | 10k (1.1 h) |
| s4a20 | same as s4a, 20k schedule | 20k |
| s4b | from c3a 30k, all demos (control for s4a) | 10k |
| s4c | from c3a 30k, successes up-weighted 3× | 10k |

### Results

**1. Benchmark B300** (val seeds 100035–103240, 300 paired episodes)

| Policy | Settings | Mean boxes | ≥2 | ≥3 | 4 reached | Success at end |
|---|---|---|---|---|---|---|
| official c1 | official (noise 1.0) | 1.25 | 35.7% | 9.0% | 1.7% | 1.0% |
| official c1 | noise 0.5 | 1.84 | 63.7% | 24.7% | 6.0% | 4.7% |
| s4a20 20k | official (noise 1.0) | 1.93 | 66.3% | 27.3% | 7.0% | 5.0% |
| **s4a 10k** | **noise 0.5** | **2.73** | 81.3% | 58.0% | 39.7% | 32.7% |
| s4a20 20k | noise 0.5 | 2.73 | 81.3% | 58.3% | 37.7% | 31.3% |

| Comparison | What it isolates | Difference [95% CI] | W / T / L |
|---|---|---|---|
| c1 n0.5 vs c1 official | inference only | +0.60 [+0.44, +0.75] | 162 / 80 / 58 |
| s4a20 vs c1, both official | training only | +0.68 [+0.53, +0.82] | 167 / 86 / 47 |
| s4a20 vs c1, both n0.5 | training only | +0.89 [+0.71, +1.06] | 187 / 59 / 54 |
| s4a 10k n0.5 vs c1 official | total | **+1.48 [+1.30, +1.67]** | 219 / 47 / 34 |
| s4a20 vs s4a 10k, both n0.5 | 20k vs 10k steps | +0.00 [−0.17, +0.17] | 89 / 115 / 96 |

**2. Fresh-scene confirmation, Dq64** (64 val scenes from seed 103548, outside B300, never used for selection). Each idea measured separately:

| Comparison | Difference [95% CI] |
|---|---|
| Noise 0.5 vs 1.0, same official weights | +0.31 [+0.03, +0.59] |
| 3-frame history (c3a vs c1, both n0.5) | +0.44 [+0.11, +0.75] |
| Success-only on top (s4a vs c3a, both n0.5) | +0.58 [+0.13, +1.03] |
| Success-only vs all-data, same budget and init (s4a vs s4b) | +0.56 [+0.08, +1.03] |

The s4b control shows the success-only gain is not just "10k more steps": all-data fine-tuning from the same start gains nothing over c3a.

**3. Dev selection, Dp32** (32 val scenes from seed 103242, used to pick checkpoints). s4a 10k at noise 0.5: 3.03 boxes. Up-weighting successes 3× (s4c) was worse than hard filtering at official settings (−0.63 [−1.00, −0.22]), so it was dropped.

**Noise re-check on the final policy (Dq64):** 0.3 → 2.94, 0.5 → 2.77, 0.7 → 2.70. No significant difference, so noise 0.5 stays.

**Reproduce:**
```bash
# 3-frame policy from the official checkpoint
python -m assignment.training.training.train_policy \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3 \
  --out runs/policy/stage3/c3a --context 3 --init checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --init-bias auto --max-sigma 0.04 --lr 1e-4 --warmup 1000 --steps 30000 --batch 1024 \
  --data-device cpu --seed 0 --save-steps 5000,10000,20000,30000
# success-only fine-tune (same data flags as above)
python -m assignment.training.training.train_policy ... --out runs/policy/stage4/s4a --context 3 \
  --init runs/policy/stage3/c3a/step-030000.pt --success-only --lr 1e-4 --warmup 500 --steps 10000
# benchmark eval, both settings
python -m assignment.training.planning.evaluate runs/policy/stage4/s4a/step-010000.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind df --start-seed 100035 --scenes 300 \
  --sample-seeds 0 --workers 2 --out-dir runs/policy/b300_s4a \
  --configs '{"generate":16,"execute":1,"noise_scale":1.0}' '{"generate":16,"execute":1,"noise_scale":0.5}'
# paired comparison
python scripts/compare_evals.py <report_a.json> <report_b.json>
```
The derived dataset (`derived/jepa-cache-4cube-20k`, `derived/latents-smwm-c3`, 6.2 GB) has to be downloaded first.

## Checklist
- [x] My changes work locally
- [x] I have not committed datasets, checkpoints, or other large generated files (`runs/` is gitignored; checkpoints are local only)
- [x] I have updated relevant documentation (CLI help and docstrings)
- [x] I have reviewed my own changes
- [x] This PR is ready for teammate review

## Notes for Reviewer
- **All results are policy-only.** The goal planner has not been run with the new policy yet (my first attempt failed on a script bug, now fixed). Whether planning still adds value on top of a 2.7-box policy is open.
- **Noise 0.5 is a different inference setting** from the official one. It only applies when the config sets `noise_scale`; the default is unchanged. The training gain holds at official settings too (+0.68 on B300).
- **Experiments ran on the earlier branch.** All results were produced with `f37177e` on `jilu/policy-training` (#6). This branch has the same policy code rebased onto `main` without the MPPI commits; the only code difference is that `noise_scale` no longer sits next to the bf16 `policy_amp` option, which stays with the planner experiments.
- **Planner experiments** (MPPI and noise-space MPPI, both negative) are kept on `jilu/planner-tuning` and are not part of this PR.
- **Feedback wanted:** is the −log 3 attention-bias approach for the 1→3 frame init acceptable? Plain weight copying also converges after about 1k steps (val loss 0.2355 vs 0.2353); the bias mainly gives an exact start.
- **Checkpoints** (157 MB each) are not in git. Recommended: `runs/policy/stage4/s4a/step-010000.pt`. Ask me for a copy.

## Next Steps
1. Goal planner (16 candidates, fp32) with the new policy, on B300.
2. B300 at noise 0.3 for s4a (the only cheap inference knob left).
3. Stage 5 self-imitation: collect the policy's own successful episodes on train scenes and fine-tune with `--extra-data` (needs a collection script; about 7 h).
