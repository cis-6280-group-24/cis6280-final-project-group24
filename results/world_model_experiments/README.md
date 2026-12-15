# World-model experiments

Manifest rows EXP-0020 to EXP-0027 (64-scene closed loop), EXP-0051 to EXP-0104 (training logs and offline screens), EXP-0049/0050 (official).
Implementation: [`wm_training_strategies.md`](../../docs/experiments/wm_training_strategies.md), `assignment/training/training/wm_strategies.py`.

Strategies compared (same init checkpoint, same on-policy data, only the predictor, action encoder and projection trained; encoder frozen):
teacher forcing (`teacher`), self-forcing (`self`), scheduled sampling (`scheduled-cosine`, `-const50`, `-sigmoid`), diffusion forcing
(`diffusion`, `diffusion-full`), plus horizon-weighting and ranking objectives (`self-hlinear`, `self-hfinal`, `self-rank`, `self-combined-*`,
`teacher-combined-1`, `teacher-hlinear`). The released checkpoint `smwm-c3` is the baseline.

## Offline screens
Held-out prediction error (h1/h4/h16) and candidate-ranking agreement/pairwise accuracy/regret for every variant at equal steps are in
[`../analysis/intermediate_checkpoint_metrics.csv`](../analysis/intermediate_checkpoint_metrics.csv) and the archived screen outputs.
Example (screen 20261212T052914Z): prediction loss released 0.00412, teacher 0.00491, self 0.00548, scheduled-cosine 0.00530.
Offline prediction loss does not by itself predict closed-loop stacking; the manifest keeps these rows as "training only".

## 64-scene closed-loop development runs (S4a policy, seed 0, preliminary)
| World model | goal16 | sequential |
|---|---:|---:|
| released smwm-c3 | 2.406 | 2.563 |
| teacher | 2.375 | 2.625 |
| self | 2.344 | 2.453 |
| scheduled-const50 | 2.219 | 2.406 |

Figure: [`../figures/preliminary_wm_strategies_dev64.png`](../figures/preliminary_wm_strategies_dev64.png). Differences are small relative to 64-scene noise.

## Official (900 episodes, sequential planner)
Released 2.434 vs teacher 2.388 (+0.047, CI [-0.050, +0.141], inconclusive). Only these two world models were evaluated officially.
Teacher summary: [`teacher_official/summary.json`](teacher_official/summary.json). Other strategies have no official evaluation.
