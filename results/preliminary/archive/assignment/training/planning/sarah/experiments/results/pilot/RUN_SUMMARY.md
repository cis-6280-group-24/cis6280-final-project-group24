# Pretrained smoke and five-scene pilot: completed run

Both runs used the downloaded pretrained policy and world model on the NVIDIA RTX 5090. No training, baseline edits, commits, or additional benchmark runs were performed.

## Runtime and coverage

- Pretrained smoke: 14.20 seconds; one state, two candidates, two future blocks; exit code 0.
- Independent smoke audit: 3.95 seconds for the verification work (approximately 7.3 seconds including Python/process startup).
- Pilot: 3326.67 seconds (55.44 minutes); five scenes, two policy seeds (0 and 2), ten episodes, 25 states, 400 candidates; exit code 0.
- Scenes: 100035, 100038, 100057, 100060, 100069. Pilot settings: one worker, CUDA GPU 0, 16 candidates, 16 future blocks (80 control steps / 8 seconds), at most 1795 control steps per baseline episode, one saved state per height per scene/seed.
- All 25 states evaluated successfully; no pending states or simulator/model errors.

## Results

Scalar averages give each scene equal weight within its height group. Confidence intervals and per-state values are in report.md and summary.json.

| Initial boxes | States | Scenes | Mean horizon MSE | Final MSE | Goal-oracle agreement | Goal regret |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 10 | 5 | 0.003225 | 0.004485 | 70% | 0.068354 |
| 1 | 10 | 5 | 0.006430 | 0.005865 | 60% | 0.604364 |
| 2 | 4 | 2 | 0.010867 | 0.011437 | 100% | 0.000000 |
| 3 | 1 | 1 | 0.017089 | 0.011521 | 0% | 1.498388 |

Final prediction MSE increased with initial count in these samples. Goal-oracle agreement did not deteriorate monotonically: it was 70%, 60%, 100%, and 0%. Goal-ranking correlations were approximately 0.868, 0.961, 0.954, and 0.982. The single 3-box state is insufficient for a population estimate or confidence interval. Taller states came from fewer, selected successful scenes.

**The task oracle is largely non-discriminating in this pilot.** No candidate increased either peak or final box count. All 16 candidates tied on final count in each of the 24 height-0/1/2 states. In the one height-3 state, 15 candidates ended with three boxes and one ended with two. The model chose a tied task optimum in every state, so task agreement is 100% and task regret is zero; those numbers do not establish good long-term planning.

One height-1 candidate temporarily lost count and recovered, and one height-3 candidate lost count by the end. Count loss is an instantaneous support proxy, not a verified collapse event.

**Interpretation:** H1 receives limited descriptive support from increasing MSE, but not from a consistent decline in goal ranking. H2 and H3 cannot be separated meaningfully with the nearly flat final-count metric here. Zero improvements do not by themselves establish policy failure: the collector selected the earliest qualifying state of each height, and completing the next placement may take longer than this eight-second chunk.

**Next research step (not launched):** collect several temporally spaced states per height, including later points in the interval before the next placement, while keeping the same 16-block horizon and candidate budget. Increase 2-box/3-box coverage across scenes before drawing causal conclusions. There is no evidence here that a training run should be started immediately.

## Verification

- Both checkpoints were instantiated through GoalPlanningAgent on CUDA; both models were in evaluation mode and their latent dimensions matched at 192.
- The explicitly supplied local world model overrides the obsolete /tmp/wmg/v2/jepa/smwm-c3/model.pt reference embedded in the policy checkpoint.
- Independent smoke verification reproduced policy samples, raw actions, observed context, prior normalized actions, predicted latents and baseline goal scores bit-for-bit.
- The independent smoke replay encoded the actual image after each group of five actions and exactly matched the saved actual trajectory; the smoke also passed reversed candidate order and exact initial-state/RGB replay.
- Every pilot state passed exact action-prefix physics and RGB replay before oracle evaluation. The pilot did not repeat every candidate in reverse order; that stronger repetition was performed in smoke mode.
- All 25 pilot archives have normalized proposals (16,16,125), raw actions (16,16,5,25), context (3,192), and previous actions (2,125). Predicted and actual latents both have shape (16,16,192); physical traces have shape (16,81). Latent index b corresponds to physical step 5*(b+1), not the initial frame.
- CPU audit verified every saved checkpoint identity, candidate normalization, history/prefix alignment, trace shape, and recomputed state/candidate metric.

Checkpoint SHA256:

- policy: 8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3
- world_model: 26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa

## Errors and prerequisites

No model-loading, simulator, replay, alignment or metric errors occurred in either completed run. The required released goals archive was initially missing and was downloaded from YongYong/cis6280-stack-datasets-v2 to dataset/goals/scripted-val300-every80/goals.npz. Hugging Face emitted an unauthenticated-download rate-limit warning, but the download succeeded. The random test goal archive was not used.

Baseline agent.py and evaluate.py retain their pre-run SHA256 hashes. Checkpoints, goals, and generated results are ignored by Git; no generated artifacts are staged or committed.

## Outputs

- [Pilot report](report.md), [summary with uncertainty](summary.json), [runtime and exact command](runtime.json), [log](run.log), [verification](verification.json).
- [State CSV](states.csv) and [candidate CSV](candidates.csv). Full replay inputs and trajectories are in states/ and traces/.
- [Smoke report](../pretrained-smoke/report.md), [smoke runtime](../pretrained-smoke/runtime.json), [independent smoke verification](../pretrained-smoke/verification.json).
- Pilot plots:
  - [h16-candidate-quality](plots/h16-candidate-quality.png)
  - [h16-candidate-ranking](plots/h16-candidate-ranking.png)
  - [h16-oracle-agreement](plots/h16-oracle-agreement.png)
  - [h16-oracle-regret](plots/h16-oracle-regret.png)
  - [h16-prediction-by-height](plots/h16-prediction-by-height.png)
  - [h16-prediction-by-horizon](plots/h16-prediction-by-horizon.png)

Absolute output directories:

- /home/sarah/projects/cis6280-final-project/assignment/training/planning/sarah/experiments/results/pilot
- /home/sarah/projects/cis6280-final-project/assignment/training/planning/sarah/experiments/results/pretrained-smoke

## Reactivate the existing environment

In PowerShell, first enter wsl -d Ubuntu. Then in the Ubuntu shell:

```bash
cd ~/projects/cis6280-final-project
source .venv/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

The environment is already installed; no reinstall is needed. The requested pilot is complete. The next work is scientific interpretation and improved state coverage, rather than rerunning this pilot unchanged.
