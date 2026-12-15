# World-model study on a 96 GB GPU

For free Colab T4 and sequential manual batches, use the
[Colab workflow](../../docs/experiments/colab_world_model.md) and
[notebook](../../assignment/training/colab_world_model.ipynb). Its separate foreground launcher
is colab.py; it does not use this launcher's concurrent scheduling.


This folder automates the world-model training study described in
[`docs/experiments/wm_training_strategies.md`](../../docs/experiments/wm_training_strategies.md):
screening, extension, benchmarking, evaluation, aggregation, and the hand-off to closed-loop
evaluation. Nothing in it has been run yet.

| File | Role |
|---|---|
| `launch.py` | `list`, `bench`, `recommend`, `run`, `status`, `evaluate`, `aggregate` |
| `suites.py` | The variants (strategy + objective) and the `priority`, `full`, `objectives` and `strategies` suites |
| `aggregate.py` | Tables (`runs`, `test-*`, `bench`) and comparison figures, each with a CSV |
| `closed_loop.py` | `check` / `export` / `commands`: hand a trained world model to the Stage 5 evaluator |

## Status of the requirements

| # | Requirement | Status |
|---|---|---|
| 1 | Horizon-weighted MSE, candidate-ranking loss, combined loss | **Added** in this change as `--objective prediction\|ranking\|combined`, `--horizon-weight uniform\|linear\|exp\|final`, and `--rank-loss listnet\|pairwise`. Before this change, every strategy used the uniform mean over the horizon. |
| 2 | Encoder and projector frozen; s4a compatibility | **Verified.** `freeze_for_training` trains only the parameters under `predictor.`, `pred_proj.` and `action_encoder.`, plus the new diffusion modules, and keeps BatchNorm in eval mode. Encoder and projector weights are never in the optimizer. The ranking loss also flows only into the predictor (unit test). One compatibility bug was found and **fixed**: checkpoints from this branch carried four `noise_*` config keys that `main`'s `JEPAConfig` rejects. That made even teacher and self checkpoints unloadable by the official evaluator. `save_model` now omits those keys for deterministic models. `closed_loop.py check` verifies, bit for bit, that the frozen tensors match the released model. |
| 3 | Start from the released fine-tuned checkpoint | **Supported.** `--init` accepts any `load_model` checkpoint, and the launcher defaults to `checkpoints/jepa/smwm-c3/model.pt`. Diffusion variants add zero-initialized noise modules, so at step 0 they predict exactly like the released model. `pretrain.pt` is optional: use it as a baseline row or as `--init`. |
| 4 | Full diffusion forcing at inference | **Not interchangeable**; see below. |
| 5 | 96 GB launcher | This folder. |
| 6 | Multi-step error and ranking accuracy | Every evaluation, during training (select scenes) and in `evaluate` (test scenes), reports `per_step`, `h1`, `h4`, `h16`, `mean`, `agree`, `pairwise` and `regret`. Aggregation tabulates them as deltas to the released model and plots them. |
| 7 | Closed-loop hand-off | `closed_loop.py`; see below. |
| 8, 9 | Transfers, setup, commands | See below. |

### Full diffusion forcing needs a different inference path

- **Simplified `diffusion`.** The prediction stays deterministic. At inference, the history tokens
  the model predicted itself are tagged with `noise_pred_level` (stored in the checkpoint). The
  rollout costs the same as the released model.
- **`diffusion-full`.** `StackJEPA.next_latent` generates every latent with `noise_sample_steps`
  Euler steps (default 10) of the rectified-flow ODE, starting from the latent mean. The rollout
  is deterministic, but:
  1. The planner's world-model cost per rollout step grows about 10×. `agent_s` must be measured
     again against the official planner (3× limit).
  2. The output is an ODE sample, not a conditional mean, so the ranking distance changes meaning.
  3. `--sample-steps` is a new inference hyperparameter to tune on the select split.
- **Where these checkpoints load.** Both diffusion kinds load only with this branch's `jepa.py`.
  `main`'s loader fails loudly with a `TypeError`; it never silently drops the noise modules. The
  planner code itself (`agent.py`, which calls `StackJEPA.rollout`) needs no change on this
  branch, because `rollout` dispatches to `next_latent`.

## What to put on the 96 GB machine

Paths are relative to the repository root.

| Needed for | Path | Source |
|---|---|---|
| Training, evaluation | `dataset/onpolicy-smwm-c3/` (all `train-*.npz` and `val-*.npz`) | `hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "onpolicy-smwm-c3/*"` |
| Training, evaluation (val subgoals); closed loop | `dataset/goals/scripted-val300-every80/goals.npz` (SHA256 `806baf20…a965`) | same repository, `--include "goals/scripted-val300-every80/*"`, or copy it from this machine |
| Init and baseline | `checkpoints/jepa/smwm-c3/model.pt` (SHA256 `26590118…21aa`) | `hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt --local-dir checkpoints`, or copy it |
| Optional baseline or init | `checkpoints/jepa/smwm-c3/pretrain.pt` | `hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/pretrain.pt --local-dir checkpoints` |
| Closed loop only | `assignment/training/shared_data/step-010000.pt` (s4a, SHA256 `97ee842d…b338`) | copy from this machine (not on Hugging Face) |
| Closed loop only (optional A) | `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` (SHA256 `8e1e0cea…88f3`) | `hf download YongYong/cis6280-stack-world-models-v2 policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints` |
| Closed loop only | Sharpa hand assets | fetched by `scripts/setup.sh` |

You don't need the raw episode shards, `derived/` caches or the BC checkpoint. The on-policy
dataset's size isn't recorded here. By default `train_wm_strategies` loads every train shard onto
the GPU, and `bench` reports it as `data_gib`. With several runs in parallel, each holds its own
copy. `--data-device cpu` keeps the shards in pinned CPU memory instead (see the 8 GB section).

## Setup

```bash
git clone <repository URL> cis6280-final-project && cd cis6280-final-project
git checkout sarah/wm-training-strategies
bash scripts/setup.sh                 # .venv with the pinned torch 2.14 world-model stack + hand assets
source .venv/bin/activate
export MUJOCO_GL=egl                  # only needed for closed-loop evaluation
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/2**30)"
# then download/copy the files in the table above
sha256sum checkpoints/jepa/smwm-c3/model.pt dataset/goals/scripted-val300-every80/goals.npz
python -m unittest tests.test_wm_strategies -v      # CPU, a few minutes; not yet run
```

## How a study runs

- **Screen → extend.** A screen run is the first `--screen-steps` (default 1000) of an
  `--extend-steps` run (default 5000), stopped with `--stop-at`. The learning-rate schedule
  (warmup 250, cosine to 0 at 5000) is therefore the extended run's schedule. `--phase extend` is
  a plain `--resume` and reproduces an uninterrupted 5000-step run exactly. The screen checkpoint
  is kept as `screen.pt`.
- **Equal steps** (`--budget steps`): every variant gets the same steps and the same batch size.
- **Equal compute** (`--budget compute`):
  1. `bench` measures seconds per step for each variant alone on the GPU.
  2. The budget is 5000 × the self-forcing (control) time per step.
  3. Each variant gets floor(budget ÷ its own time per step) steps, fixed before launch, so
     running jobs side by side doesn't distort it.
  4. Screens stop at the same fraction (1000/5000) of each variant's steps.
- **Batch size and concurrency** (`bench` → `recommend`):
  - For each variant, `recommend` picks the smallest batch that reaches 90% of its best samples/s
    without exceeding 85% of GPU memory.
  - The common batch is the smallest of these, because every variant must use the same batch.
  - Concurrency is how many of the largest runs fit in memory, capped at 3.
  - The learning rate is not rescaled. 256 / 1e-4 are the Stage 4 values, and `--batch 256` stays
    the default unless you pass `--batch auto`.
- **Mixed precision.** bfloat16 autocast with fp32 weights and optimizer is the default
  (`--precision auto`). `--precision fp32` turns it off.
- **Resuming.** Rerun the same command after any interruption. Finished phases are skipped,
  partial runs resume from `last.pt`, and a per-run lock prevents two launchers from training the
  same run.
- **Validation and test.** Val scenes are split by a fixed hash into `select`, used during
  training and for `model.pt`, and `test`, used only by `evaluate`. Train and val scenes are
  disjoint, and training refuses to start otherwise.
- **Caveat on the released baseline.** The released `model.pt` was fine-tuned on the same train
  shards and selected on all val scenes, test scenes included. On the test split, the released
  row is therefore slightly optimistic, while the trained variants are not.

## Commands

### Full suite (15 variants, equal steps and equal compute)

```bash
L="python -m scripts.wm_experiments.launch"
R=runs/wm-study
$L list
$L bench --root $R --suite full                                    # ~15 x 5 short subprocesses
$L recommend --root $R --suite full
$L run --root $R --suite full --phase screen --budget steps --batch 256 --dry-run   # inspect
$L run --root $R --suite full --phase screen --budget steps --batch 256
$L status --root $R
$L run --root $R --suite full --phase extend --budget steps --batch 256 --top 8     # 8 best screens + control
$L run --root $R --suite full --phase screen --budget compute --batch 256
$L run --root $R --suite full --phase extend --budget compute --batch 256 --top 8
for B in steps compute; do
  $L evaluate --root $R --suite full --budget $B --which screen
  $L evaluate --root $R --suite full --budget $B --which final
  $L evaluate --root $R --suite full --budget $B --which selected
done
$L aggregate --root $R                                             # -> runs/wm-study/report/
```

### Short prioritized suite (if GPU time is limited)

These six variants, in priority order, cover:

- self forcing (control)
- teacher forcing
- cosine scheduled sampling
- self forcing combined with ListNet ranking
- linearly horizon-weighted self forcing
- simplified diffusion forcing

```bash
L="python -m scripts.wm_experiments.launch"; R=runs/wm-priority
$L bench --root $R --suite priority --batches 256 512 1024
$L run --root $R --suite priority --phase screen --budget steps --batch 256
$L evaluate --root $R --suite priority --budget steps --which screen
$L run --root $R --suite priority --phase extend --budget steps --batch 256 --top 3
$L evaluate --root $R --suite priority --budget steps --which final
$L aggregate --root $R
```

If even less time is available, run only the screen and `evaluate --which screen`. The equal-
compute arm is the next addition after that.

### Outputs

Each run's training files go in `runs/wm-study/<equal-steps|equal-compute>/<variant>/`:

- `run.json`, `launch.json`, `train-log.jsonl`
- `last.pt`, `latest.pt`, `model.pt`, `screen.pt`, `final.pt`
- `launcher-*.log`

Evaluation files go in `runs/wm-study/<budget>/`:

- `eval-<screen|final|selected>-test.json` / `.md`
- `figures-*/`: error by horizon, latent trajectories, ranking scatter, ranking summary

The cross-run report goes in `runs/wm-study/report/`:

- `runs.csv` / `runs.md`
- `test-*.csv` / `.md` / `.png`, with deltas to the released model
- `curves-<budget>-<regret|pairwise|h16>.png`
- `bench.csv` / `bench.png`

## Running the priority suite on an 8 GB laptop GPU (Jilu's RTX 4060)

The 96 GB defaults don't fit an 8 GB card. The default loads all train shards onto the GPU and
runs up to 3 jobs at once. On the laptop, use:

- **`--data-device cpu`**. The train shards stay in pinned CPU RAM. Each step draws its random
  indices on the GPU with the same seeded generator, gathers that batch on the CPU and copies only
  the batch to the GPU. The batches are bit-identical to the GPU-resident path
  (`CpuStoreTest`), so the splits, seeds and resume behaviour are unchanged. Only speed differs.
  You need free RAM of roughly `data_gib` plus a few GB; `bench` prints `data_gib`.
- **`--concurrency 1`**. Runs go one after another.
- **Mixed precision** (`--precision auto`, the default). The RTX 4060 supports bfloat16 natively.
- **Batch 256 if it fits.** That matches the Stage 4 value and the 96 GB runs, so results stay
  comparable. If `bench` reports `oom` for any priority variant at 256, use 128 for **every**
  variant. Equal batches are what makes the comparison fair. The learning rate is not rescaled,
  so mention batch 128 when reporting.

Use Linux or WSL2 with a recent NVIDIA driver. Run everything from the repository root.

### 1. Setup (once)

```bash
git clone https://github.com/cis-6280-group-24/cis6280-final-project-group24.git cis6280-final-project
cd cis6280-final-project
git checkout sarah/wm-training-strategies
bash scripts/setup.sh
source .venv/bin/activate
python -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, p.total_memory/2**30, torch.cuda.is_bf16_supported())"
free -g                                  # free RAM must exceed the data_gib reported by bench
python -m unittest tests.test_wm_strategies -v   # includes the CPU-store equivalence test
```

### 2. Data downloads (training only, no closed-loop files needed)

```bash
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset \
  --include "onpolicy-smwm-c3/*" "goals/scripted-val300-every80/*"
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt --local-dir checkpoints
sha256sum checkpoints/jepa/smwm-c3/model.pt dataset/goals/scripted-val300-every80/goals.npz
# compare against the hashes in "What to put on the 96 GB machine"
du -sh dataset/onpolicy-smwm-c3
```

### 3. Memory and throughput benchmark (about 15 minutes)

```bash
L="python -m scripts.wm_experiments.launch"
LAPTOP="--root runs/wm-laptop --suite priority --data-device cpu --mem-fraction .9 --max-concurrency 1"
$L bench $LAPTOP --batches 64 128 256
$L recommend $LAPTOP
cat runs/wm-laptop/bench/bench.json   # per variant x batch: oom, peak_reserved_gib, samples_per_s, data_gib
```

Choose `B=256` unless some variant shows `oom` at 256 or a `peak_reserved_gib` above about 7.2.
In that case choose `B=128`.

Rough duration: the total time for each phase is the sum over variants of steps × `sec_per_step`.
`steps` is 1000 for the screen and 4000 more for the extension.

### 4. Overnight screening (sequential, 6 runs × 1000 steps)

```bash
B=256
nohup $L run $LAPTOP --phase screen --budget steps --batch $B --concurrency 1 \
  > runs/wm-laptop-screen.log 2>&1 &
tail -f runs/wm-laptop-screen.log        # Ctrl-C stops tail only, not training
$L status --root runs/wm-laptop
```

Keep the laptop plugged in, and set its sleep and lid settings by hand so it doesn't suspend
overnight.

### 5. Resuming after an interruption

Run exactly the same command again, with the same `B`:

```bash
nohup $L run $LAPTOP --phase screen --budget steps --batch $B --concurrency 1 \
  >> runs/wm-laptop-screen.log 2>&1 &
```

Finished runs are skipped, and partial runs continue from their `last.pt` with the saved RNG
states. Because `--data-device` is not a run setting, a run may also resume with a different
value. Never change `B` between screen, resume and extension.

### 6. Evaluation, optional extension, aggregation

```bash
$L evaluate $LAPTOP --budget steps --which screen
# second night, optional: extend the control + the 3 best screens to 5000 steps
nohup $L run $LAPTOP --phase extend --budget steps --batch $B --concurrency 1 --top 3 \
  > runs/wm-laptop-extend.log 2>&1 &
$L evaluate $LAPTOP --budget steps --which final
$L aggregate --root runs/wm-laptop
```

Send back `runs/wm-laptop/` without `last.pt` files: `tar --exclude=last.pt -czf wm-laptop.tgz runs/wm-laptop`.
The equal-compute arm (`--budget compute`) works the same way, but it is left out of the
laptop plan to save time.

## Closed-loop evaluation of the selected world model

Choose the world model on the **test** split. Rank by `regret` and `pairwise`, and check that `h16`
didn't degrade. Then:

```bash
W=runs/wm-study/equal-steps/self-combined-1/final.pt
python -m scripts.wm_experiments.closed_loop check $W          # frozen encoder bit-identical, loader, rollout cost
python -m scripts.wm_experiments.closed_loop commands $W --name combined1 --workers 10 --official
```

`commands` prints:

1. The official evaluator command for **s4a + GoalPlanningAgent (best of 16, tau 0.25,
   noise_scale 0.5) with the new world model**. This is configuration C of the final evaluation
   with only `--world-model` changed, on 300 scenes with sample seeds 0, 2 and 3.
2. Optionally (`--official`), the same command for the official policy + planner.
3. The `scripts/compare_evals.py` paired comparison against the released-world-model C reports,
   and how to compute the `agent_s` ratio against the final evaluation's A on the same GPU and
   workers.

For deterministic checkpoints, it also prints the equivalent
`scripts.final_evaluation.launch run --world-model … --allow-hash-mismatch` command for the
`sarah/final-evaluation` branch. Noise-conditioned checkpoints must be evaluated from this branch.
The planning and evaluator code here is identical to `main`; only `jepa.py` differs.

Keep the 3× limit in mind: with a deterministic predictor, the agent's cost is unchanged.
`diffusion-full` multiplies world-model cost by `--sample-steps`.
