# Policy experiments

Source: PR #7 ([`PR7.md`](PR7.md), retrieved Dec 14, 2026). All numbers below are **teammate-reported**; the raw evaluator JSONs
were not included in the PR, so they are preliminary and are not pooled with locally produced results.
Manifest rows EXP-0116 to EXP-0130.

Changes studied (policy only, encoder and world model frozen): lower sampling noise at inference (`noise_scale`),
3 frames of history as policy input, fine-tuning on successful demonstrations only.

| Policy | Training | Noise | Reported mean boxes (300 scenes, seed 0) |
|---|---|---|---:|
| `c1` (course policy) | released | 1.0 | 1.25 |
| `c1` | released | 0.5 | 1.84 |
| `s4a20` | 20k steps | 1.0 | 1.93 |
| `s4a` (selected policy) | 10k steps | 0.5 | 2.73 |
| `s4a20` | 20k steps | 0.5 | 2.73 |

Variants `c3a`, `c1ctl`, `s4a`, `s4a20`, `s4b`, `s4c` are training runs (EXP-0116 to 0121) with only PR-level evidence. Paired 64-scene
development comparisons reported in the PR: noise 0.5 vs 1.0 +0.31; `c3a` vs `c1` +0.44; `s4a` vs `c3a` +0.58; `s4a` vs `s4b` +0.56.

**Local official-protocol re-measurement** (900 episodes): S4a policy only, noise 0.5, scored 2.289 mean boxes
(seed 0 alone: 2.297), lower than the PR's 2.73 on seed 0. The PR numbers come from a different machine; hardware/environment differences are a possible explanation that was not tested. See
[FAILURE_ANALYSIS](../../docs/FAILURE_ANALYSIS.md). Local result: [`../baselines/s4a_policy_only/`](../baselines/s4a_policy_only/summary.json).
