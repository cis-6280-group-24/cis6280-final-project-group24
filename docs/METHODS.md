# Methods

Research question: with the simulator, latent world model and task metric fixed, can better policy training, better test-time
planning, or a better-trained world-model predictor increase how many of four boxes the dexterous hand stacks? All alternatives that were
implemented are listed, not only the selected one. Results: [`results/README.md`](../results/README.md).

## Pipeline (as implemented)
```mermaid
flowchart LR
  RGB[two wrist-camera RGB views] --> ENC[frozen image encoder]
  ENC --> Z[latent z]
  Z --> POL[diffusion-forcing latent policy<br/>samples action-chunk candidates]
  POL -->|16 candidates, 16 blocks = 8 s| WM[StackJEPA predictor<br/>predicts future latents]
  GOAL[subgoal latents every 80 steps] --> SCORE
  WM --> SCORE[planner scoring]
  SCORE -->|execute 1 block, replan| ACT[25-DoF action]
```
The encoder is always frozen, so the latent space, subgoal latents and policy stay valid when the predictor changes.

## Policy (`assignment/training/training/policy.py`, `train_policy.py`, `policy_data.py`)
Course policy `c1` is the released diffusion-forcing latent policy. Improvements from PR #7: (1) `noise_scale` scales the flow sampler's start noise
at inference (0.5 selected); (2) 3 frames of history as input; (3) fine-tuning on successful demonstrations only; resumable, memory-efficient training
(`durable_checkpoint.py`, `mapped_shards.py`). Variants `c3a`, `c1ctl`, `s4a` (10k steps, selected), `s4a20`, `s4b`, `s4c` were trained; see
[`results/policy_experiments/`](../results/policy_experiments/README.md).

## Planners (`assignment/training/planning/`)
All score the policy's candidate action chunks with the world model against visual subgoals; `tau = 0.25` is the arrival threshold.
| Planner | File | Rule |
|---|---|---|
| none (policy only) | `agent.py` `LatentPolicyAgent` | One sample executed directly |
| Best-of-16 goal planner (reference A) | `agent.py` `GoalPlanningAgent` | Pick the candidate whose last predicted latent is closest to the current goal |
| **Sequential subgoal (selected)** | `sequential.py` | Lexicographic: arrival, then positive progress toward the next goal, then closeness to the current goal, then index. No extra proposals or rollouts |
| Elite-noise refinement | `elite_noise.py` | Refine the best candidates with perturbed noises (4 elites x 4 refinements, sigma 0.3) |
| Action-space MPPI | MPPI agent (`tests/test_mppi.py`) | Optimize action chunks directly; clearly worse in every comparison |
| Noise-space MPPI | MPPI agent (`tests/test_noise_mppi.py`) | MPPI over sampler noise (16+16 proposals); highest compute |
| 32 candidates | config only | Same best-of-N rule with N = 32 |

## World-model training strategies (`wm_strategies.py`, `train_wm_strategies.py`; details in [`docs/experiments/wm_training_strategies.md`](experiments/wm_training_strategies.md))
Same initial checkpoint and on-policy data; only the predictor, action encoder and output projection train.
- **Teacher forcing** — every step conditions on ground-truth latents (exposure bias at inference).
- **Self-forcing** — later steps condition on the model's own predictions, with gradients through the rollout.
- **Scheduled sampling** — mixes ground truth and own predictions (`cosine`, `const50`, `sigmoid` schedules).
- **Diffusion forcing** — per-step noise-level conditioning (`diffusion`, experimental `diffusion-full`).
- **Objectives** — horizon weighting (`hlinear`, `hfinal`) and candidate-ranking losses (`rank`, `combined-*`).
The released `smwm-c3` checkpoint is the baseline. Success-only data and extra on-policy data are covered in the strategies document.

## Not implemented
Contact-aware predictor fine-tuning: a feasibility audit found no contact supervision or saved states in any of the 628 existing shards
([`results/diagnostics/`](../results/diagnostics/README.md)). Treated as future work in [LIMITATIONS_AND_FUTURE_WORK](LIMITATIONS_AND_FUTURE_WORK.md).

## Evaluation protocol (unchanged)
`python -m assignment.training.planning.evaluate`, 300 validation scenes, sample seeds 0, 2, 3, 4 target boxes, horizon 1795, 128x128 resolution.
Compute ratio = mean agent seconds per episode divided by reference planner A on the same GPU and worker count (limit 3x).
