# World-model training strategies: teacher forcing, self-forcing, scheduled sampling, diffusion forcing

This study compares four ways of training the StackJEPA predictor and measures how each affects
autoregressive prediction accuracy and candidate ranking for planning. Everything here is
infrastructure. No training run, data collection, or simulator benchmark has been launched.

| File | Role |
|---|---|
| `assignment/training/training/wm_strategies.py` | The four losses and the sampling schedules |
| `assignment/training/training/train_wm_strategies.py` | Training CLI: `--strategy`, checkpointing and `--resume` |
| `assignment/training/training/evaluate_wm_strategies.py` | Scores baselines and variants on the same validation states |
| `assignment/training/training/jepa.py` | Optional noise-level conditioning for diffusion forcing (off by default) |
| `assignment/training/training/finetune_onpolicy.py` | Shared rollout and metrics (adds `pairwise`, `per_step`, `final`, `mean`) |
| `assignment/training/data/collect_onpolicy.py` | Now gives multi-frame policies their full history, plus `--noise-scale` |
| `tests/test_wm_strategies.py` | CPU unit tests |
| `scripts/wm_experiments/` | Launcher for the 96 GB GPU (screen/extend, equal steps/compute, bench, aggregation, closed-loop hand-off); see its README |

## Shared setup

Every strategy starts from the same checkpoint and trains the same parameters on the same data.
Any `load_model` checkpoint works as `--init`: the released finetuned `smwm-c3/model.pt` (the
launcher default; no pretraining needed) or `smwm-c3/pretrain.pt` (a Stage 4 rerun from scratch).

- **Trained:** the predictor, its output projection (BatchNorm kept in eval mode) and the action
  encoder. For diffusion forcing, also a new noise-level embedding that starts at zero.
- **Frozen:** the image encoder and projector. The latent space therefore doesn't change, so the
  released policy, the three-frame policy from PR #7, the pre-encoded latents and all subgoal
  latents remain valid. The policy is never loaded during training.
- **Data:** the Stage 4 on-policy shards (`onpolicy-smwm-c3`, or ones collected with
  `collect_onpolicy`). One sample contains:
  - the real context latents $z_0,\dots,z_{C-1}$ ($C = 3$),
  - the $C-1$ action blocks executed between them,
  - one candidate chunk of action blocks $a_{C-1},\dots,a_{C+H-2}$,
  - the true latents $z_C,\dots,z_{C+H-1}$ reached by executing that chunk ($H = 16$).

The predictor $f_\theta$ reads a window of $C$ input tokens and their action blocks and predicts
the next latent. Write $x_j$ for the token at sequence position $j$; the strategies differ only in
what $x_j$ is. The first $C$ inputs are the real context, so $x_j = z_j$ for $j < C$. Step $h$
predicts

$$\hat z_{C+h} = f_\theta\big(x_{h:h+C},\ a_{h:h+C}\big), \qquad h = 0,\dots,H-1,$$

and every strategy reports the vector of per-step losses

$$\ell_h = \tfrac1{BD}\textstyle\sum_{b}\lVert \hat z_{C+h} - z_{C+h}\rVert^2 .$$

The training loss is $\frac1H\sum_h \ell_h$. Only the definition of the inputs $x_j$ for $j \ge C$
changes between strategies.

## The four strategies

### Teacher forcing (`--strategy teacher`)

$$x_j = z_j .$$

Every window holds ground truth, so all $H$ steps run as one batched predictor call over $B\cdot H$
windows, built with `unfold`. Gradients only pass through one-step predictions. This is the
pretraining objective from Stage 2 applied to on-policy chunks. Its weakness is exposure bias: at
inference the model conditions on its own predictions, a distribution it never saw in training.

### Self-forcing (`--strategy self`)

$$x_j = \hat z_j \quad (j \ge C), \qquad \text{gradients flow through the whole chain } \hat z_{C}\to\dots\to\hat z_{C+H-1}.$$

Training matches the open-loop rollout the planner runs. This is exactly the existing Stage 4
objective: the strategy calls `finetune_onpolicy.rollout(..., grad=True)` unchanged, and a test
asserts bit-equality. With the default settings it is the same objective and the same
hyperparameters that produced the released `smwm-c3/model.pt`. It costs $H$ sequential predictor
calls plus backpropagation through the full chain.

### Scheduled sampling (`--strategy scheduled`)

$$x_j = m_j\,\hat z_j + (1-m_j)\,z_j, \qquad m_j \sim \text{Bernoulli}\big(p(s)\big) \text{ i.i.d. per sample and step}.$$

The probability $p(s)$ of feeding the model its own prediction moves from an initial to a final
value over training. Let the ramp run from fraction `--ss-start` to fraction `--ss-end` of the
run, and let $r \in [0,1]$ be the clipped progress through that ramp. Then
$p = p_{\text{init}} + (p_{\text{final}}-p_{\text{init}})\,g(r)$, with:

| `--ss-schedule` | $g(r)$ |
|---|---|
| `linear` | $r$ |
| `cosine` | $\tfrac12(1-\cos\pi r)$: slow at both ends |
| `sigmoid` | logistic $\sigma(10(r-\tfrac12))$, rescaled to hit 0 and 1 exactly. This is Bengio et al.'s inverse-sigmoid decay, written as the probability of using the model. |
| `constant` | $p = p_{\text{final}}$ throughout |

$p_{\text{init}}$ and $p_{\text{final}}$ are set with `--ss-initial` and `--ss-final` (the old
names `--ss-min` and `--ss-max` still work). Both can be any value in $[0, 1]$, including a final
value below the initial one. Some useful settings:

| Goal | Flags |
|---|---|
| Classic curriculum, teacher to self | `--ss-schedule linear` (defaults 0 → 1) |
| Stop at a partial mixture | `--ss-schedule cosine --ss-initial 0 --ss-final 0.5` |
| Constant mixed teacher/self-forcing | `--ss-schedule constant --ss-final 0.5` |
| Start mixed, finish fully self-forced | `--ss-initial 0.25 --ss-final 1` |

The step used is the global step, so a resumed run continues the schedule exactly.

**Design decision on gradients.** By default, gradients flow through the predictions that get fed
back. This makes the method interpolate exactly between the other two: at $p = 0$ it equals
teacher forcing, and at $p = 1$ it equals self-forcing. Tests check both endpoints and a
mixed mask. `--ss-detach` gives classic scheduled sampling, where fed-back predictions are
treated as constants.

### Diffusion forcing (`--strategy diffusion`)

In the course, diffusion forcing trains a causal sequence model in which **every token has its own
independent noise level**. The policy in `policy.py` applies it to action tokens. Here it is
applied to the predictor's **latent** tokens:

$$k_j \sim \mathcal U(0, k_{\max}) \text{ i.i.d. over } j \text{ and samples (a token is clean with probability } p_{\text{clean}}),$$
$$x_j = \mu + \sigma \odot \big((1-k_j)\,\tfrac{z_j-\mu}{\sigma} + k_j\,\varepsilon_j\big), \qquad \varepsilon_j \sim \mathcal N(0, I).$$

- The corruption is the same rectified-flow interpolation the policy uses, done in standardized
  latent space. $\mu$ and $\sigma$ are per-dimension statistics of the training context latents,
  saved as buffers in the checkpoint.
- All input tokens are corrupted independently, including the real context.
- The predictor is told each token's level. A sinusoidal embedding of $k_j$ goes through a small
  MLP and is added to that token's AdaLN action conditioning.
- The target is still the clean next latent $z_{C+h}$.
- Training is parallel, so it costs about the same as teacher forcing.

At rollout time, real context tokens get $k = 0$. Tokens the model generated itself get
$k = k_{\text{pred}}$ (`--df-pred-level`, stored in the checkpoint). This is diffusion forcing's
stabilization trick: telling the model its own outputs are "slightly noisy" so it trusts them
less. `evaluate_wm_strategies --pred-level` sweeps $k_{\text{pred}}$ without retraining.

**Why this approach.** Exposure bias happens because training inputs are clean while inference
inputs carry the model's own errors. Self-forcing and scheduled sampling fix this by feeding back
the model's actual errors, which requires slow sequential rollouts. Diffusion forcing instead
substitutes a Gaussian corruption whose size the model is told. That keeps training parallel and
teaches the model how much to rely on each history token.

**Decisions and limits:**

- **The noise embedding starts at zero.** A model converted with `jepa.with_noise_conditioning`
  predicts exactly like its parent until it's trained. Diffusion forcing therefore starts from the
  same function as the other strategies. A test checks this.
- **The predictor stays a deterministic regressor.** This simplified variant takes diffusion
  forcing's noised, level-aware history, not its generative target. The full method is the
  separate `diffusion-full` strategy below.
- **One level for all generated tokens.** Inference tags every generated token with the same
  constant $k_{\text{pred}}$. A pyramid schedule, where $k$ grows with rollout depth, would be a
  natural follow-up.
- **Compatibility.** `JEPAConfig` gains `noise_cond=False` and `noise_pred_level=0.0`. Older
  checkpoints load unchanged and behave as before. On the released checkpoint, `rollout` was
  verified bit-identical to `main`. Diffusion-forcing checkpoints go through the same
  `predict`/`rollout` calls, so the planners in `planning/agent.py` can use them unchanged.

### Full diffusion forcing (`--strategy diffusion-full`, experimental)

This variant makes the world model generative, as in the original method: the token being
predicted is noised as well, and the predictor learns to denoise it.

**Training.** Every token of the whole $C+H$ sequence gets an independent level
$k_j \sim \mathcal U(0,1)$ and is corrupted the same way as above, giving $\tilde x_j$. Position
$i$ of a window receives two things:

- its input token $\tilde x_i$ with level $k_i$ (as in the simplified variant), and
- the noisy token it must predict, $\tilde x_{i+1}$ with level $k_{i+1}$. This enters through a
  zero-initialized projection `target_in` and a level embedding `target_embed`, both added to that
  position's AdaLN conditioning.

The output is an estimate $\hat z_{i+1}$ of the clean latent (x0-prediction), and the loss is the
same per-step MSE against $z_{C+h}$:

$$\ell_h = \big\lVert f_\theta\big(\tilde x_{h:h+C},\, k_{h:h+C};\ \tilde x_{h+1:h+C+1},\, k_{h+1:h+C+1};\ a_{h:h+C}\big)_{\text{last}} - z_{C+h}\big\rVert^2 .$$

Causal attention means position $i$ only sees $\tilde x_{\le i+1}$. Training is one batched call,
like teacher forcing. Levels must reach 1 because sampling starts from pure noise, so
`--df-max-level` is fixed at 1; `--df-clean-prob` still applies.

**Rollout.** Each step generates the next latent with `noise_sample_steps` Euler steps of the
rectified-flow ODE (`--df-sample-steps`, default 10), from $k=1$ to $0$:

1. Start at the latent mean.
2. At each level $k$, predict $\hat x_0$, derive the implied noise
   $\hat\varepsilon = (y - (1-k)\hat x_0)/k$, and step to
   $y \leftarrow (1-k')\hat x_0 + k'\hat\varepsilon$.

The earlier window positions are given their known successors (real or previously generated, at
their own levels), so only the new token is unknown. Generated tokens enter the history at
$k_{\text{pred}}$, exactly as in the simplified variant.

Sampling starts at the mean, so it is **deterministic**: the planner needs no extra randomness and
its candidate scores stay reproducible. It routes through the same `rollout`/`next_latent` calls,
so `planning/agent.py` needs no change. Because the new projections start at zero, a freshly
converted model rolls out exactly like its parent (tested).

| | `diffusion` (simplified) | `diffusion-full` |
|---|---|---|
| What is noised | Input (history) tokens | Every token, including the predicted one |
| What the model is told | Each input token's level | Input levels, plus the noisy target and its level |
| Output | Deterministic regression of $z_{t+1}$ | Denoised estimate of $z_{t+1}$, sampled iteratively |
| Training cost per step | 1 batched call | 1 batched call (plus a small projection) |
| Rollout cost per predicted latent | 1 predictor call | `noise_sample_steps` calls (default 10) |
| Extra parameters | `noise_embed` | `noise_embed`, `target_in`, `target_embed` |
| Planner use | Unchanged | Unchanged interface, but about 10× slower world-model rollouts |
| What it tests | Whether level-aware noisy history reduces exposure bias | Whether a generative next-latent model ranks candidates better |

**Limits.**

- Sampling is deterministic from the mean, so the planner sees one representative rollout rather
  than an expected cost over samples. Stochastic sampling, or averaging several samples per
  candidate, would multiply planning cost again.
- The x0 loss is unweighted across levels.
- `evaluate_wm_strategies --sample-steps` changes the number of denoising steps without
  retraining, which makes the accuracy/speed trade-off easy to measure.

## Objectives: horizon weighting and candidate ranking

`--objective` is independent of `--strategy`:

| Objective | Loss |
|---|---|
| `prediction` (default) | $\frac1H\sum_t w_t\,\mathrm{MSE}_t$ of the strategy, with weights from `--horizon-weight` normalized to mean 1 |
| `ranking` | Candidate-ranking loss only (needs `--strategy self`) |
| `combined` | prediction loss + `--rank-weight` × ranking loss |

**Horizon weights:**

- `uniform`: the plain mean used until now.
- `linear`: $w_t \propto t$.
- `exp`: $w_t \propto \gamma^{t-1}$, with `--horizon-gamma`.
- `final`: only the last step, which is the latent the planner scores.

Because the weights have mean 1, the learning rate keeps its meaning.

**Ranking loss.** Each step draws `--rank-states` train states and `--rank-candidates` of their
recorded candidate chunks.

1. Every candidate is rolled out open loop and differentiably from the real context, the same
   rollout the planner runs (`finetune_onpolicy.rollout`).
2. Candidates are ranked by the squared distance of their final latent to a target, comparing the
   true final latents with the predicted ones.
3. `--rank-loss listnet` applies a softmax cross-entropy between the true and predicted orderings;
   it weights the best candidates most. `--rank-loss pairwise` applies a logistic loss over every
   pair with distinct true costs.
4. Costs are divided by the per-state standard deviation of the true costs (times
   `--rank-temperature`), so only the within-state comparison matters.

**Why an anchor instead of the subgoal.** The collector records a subgoal index only on val scenes,
so train states have no subgoal. The training target is therefore an **anchor**: the true final
latent of one randomly chosen candidate of the same state, which is then excluded from the list.
This teaches the predictor to preserve how candidate outcomes are arranged relative to each
other. Validation still measures ranking against the real subgoals (`agree`, `pairwise`,
`regret`), so it is the arbiter of whether the proxy helps.

The ranking batches come from their own RNG stream. Prediction batches are therefore identical
across objectives for a given seed. The ranking loss adds rank_states × rank_candidates
sequential rollouts per step; `compute_profile` and `bench` account for this.

## Inference with the diffusion variants

**Simplified diffusion forcing** stays a deterministic predictor. Self-predicted history tokens are
tagged with `noise_pred_level`, and the rollout costs the same as the released model's.

**Full diffusion forcing is not interchangeable with the deterministic predictor:**

- `next_latent` integrates `noise_sample_steps` Euler steps of the rectified-flow ODE per
  predicted latent. The planner's world-model cost therefore grows by that factor, which matters
  for the 3× compute limit.
- The latent it produces is a deterministic ODE sample from the latent mean, not a conditional
  mean.

Both diffusion kinds need this branch's `jepa.py` to load. Deterministic checkpoints are saved
without the diffusion config fields (`jepa.portable_config`), so they load on `main` and in the
official evaluator unchanged. The planner itself needs no code change: `agent.py` calls
`StackJEPA.rollout`, which dispatches to `next_latent`.

## Comparability

| | teacher | self | scheduled | diffusion | diffusion-full |
|---|---|---|---|---|---|
| Predictor calls per step | 1 (B·H windows) | H sequential | H sequential (1 when p = 0) | 1 (B·H windows) | 1 (B·H windows) |
| Backprop through the rollout | no | yes | where predictions are fed back | no | no |
| Extra trainable parameters | – | – | – | noise embedding (~0.1M) | noise and target embeddings (~0.2M) |
| Rollout cost per latent (eval/planning) | 1 | 1 | 1 | 1 | `--df-sample-steps` |

Settings shared by every strategy: data shards, `--init`, `--batch 256`, `--lr 1e-4` (AdamW,
weight decay 1e-3, 1,000-step warmup then cosine decay), `--horizon 16`, `--steps 60000`, gradient
clipping at 1.0, and `--seed`.

### Equal steps or equal compute

Every strategy evaluates the same B·H predictor windows forward and backward per step, so **FLOPs
per step are essentially equal**. What differs is how many of those calls must run one after
another: teacher and diffusion forcing make one batched call, while self-forcing and scheduled
sampling make H sequential calls. That changes wall-clock time and activation memory, not
arithmetic. Two comparison modes are supported:

| Mode | Flags | What is equal |
|---|---|---|
| Equal training steps (default) | `--budget steps --steps 60000` | Samples, optimizer updates, FLOPs |
| Equal compute | `--budget time --budget-seconds 14400` | Measured training time on the GPU |

**How `--budget time` works:**

1. Before training, it times `--calibrate-steps` steps (default 30, after 3 warm-up steps) on a
   throwaway copy of the model and optimizer. Its generators are separate and the global RNG is
   restored, so calibration doesn't change the run. A test checks that the weights come out
   identical to an equal-steps run of the same length.
2. It sets the step count to $\lfloor \text{budget} / \text{median sec per step} \rfloor$.
3. The learning-rate schedule and the scheduled-sampling ramp then run over that step count, so
   every strategy goes through a complete schedule within its budget.

The resolved step count and the calibration (seconds per step, device, GPU name) are stored in
`run.json` and `last.pt`. `--resume` reuses them rather than recalibrating.

Calibration includes only training steps, not evaluation or checkpointing. Run every strategy on
the same idle GPU. To plan a study first, `--calibrate-only` prints each strategy's seconds per
step and its step counts for a few budgets without writing anything.

Every log row also records the cumulative training time, `train_s`, and `final.pt` stores it.
Equal-steps runs can therefore also be compared at matching training times after the fact, using
`latest.pt` snapshots or the evaluation rows.

Every run's settings are written to `run.json`, including the exact list of shard files. Training
reads the shards once and never reloads them, so all methods see an identical dataset.

## Scene-disjoint test split

The on-policy validation shards are split by **scene** into two parts that share no scenes:

- **select:** used for evaluations during training and for choosing `model.pt`.
- **test:** never touched by training; used for the final comparison.

A scene lands in the test part when a fixed hash of its seed (`sha256('wm-scene-split-v1:<seed>')`)
falls below `--test-fraction` (default 0.5). The split therefore:

- doesn't depend on shard order or on which shards exist,
- is identical in training and evaluation,
- is nested: lowering the fraction only removes scenes from the test part.

`run.json` lists the `select_scenes` and `test_scenes`. Training also refuses to start if any
scene appears in both the train and validation shards.

`evaluate_wm_strategies` scores the **test** part by default (`--split test|select|all`). It reads
the test fraction stored in the trained checkpoints and refuses a different one, because that
would move selection scenes into the test set. Baseline checkpoints carry no fraction and simply
follow the trained ones.

## Metrics

Run `finetune_onpolicy.evaluate`, which `evaluate_wm_strategies` calls, on the validation shards.
Each validation state rolls out every candidate chunk open loop for the full recorded horizon (16
blocks), whatever `--horizon` training used.

| Key | Meaning |
|---|---|
| `per_step`, `h1`, `h4`, `h16` | Latent MSE at each rollout step |
| `final` | MSE at the last step (same as `h16` at the default horizon) |
| `mean` | MSE averaged over steps |
| `agree` | Top-1 ranking accuracy: does the candidate whose predicted final latent is closest to the subgoal match the truly closest one? |
| `pairwise` | Fraction of candidate pairs ordered the same way by predicted and true subgoal distance. Pairs with tied true distances are excluded; 0.5 is chance. |
| `regret` | True distance of the predicted pick minus the best true distance, divided by the state's standard deviation of true distances |

The existing keys `h1`, `h4`, `h16`, `agree` and `regret` are unchanged, so Stage 4 logs remain
comparable.

## Checkpoints and resuming

Each run writes these files to `--out`:

| File | Contents |
|---|---|
| `run.json` | Resolved settings (`run-resume<step>.json` on resume) |
| `train-log.jsonl` | Training rows (`loss`, `h1`, `hlast`, `grad`, `prob`, `lr`, `sec_per_step`) and evaluation rows |
| `last.pt` | Model, optimizer, scheduler, data and strategy RNG states, global torch/CUDA RNG, best score. Written every `--save-every` steps and at `--stop-at`. |
| `latest.pt` | Model at the latest evaluation |
| `model.pt` | Model with the best validation regret |
| `final.pt` | Model at the last step |

`latest.pt`, `model.pt` and `final.pt` use the `load_model` format, so the planners and
`evaluate_wm_strategies` can load them directly.

**Resuming:**

- `--resume` continues from `last.pt`. It refuses if any setting that defines the run differs
  (`RUN_KEYS`) or if the model configuration differs.
- `--stop-at N` ends one invocation at step N, which lets you split a long run into chunks.
- Without `--resume`, an existing `last.pt` stops the run rather than overwriting it.
- On CPU, a split-and-resumed run reproduces an uninterrupted run bit for bit, for every strategy
  (tested). On GPU, non-deterministic kernels can cause tiny differences.

**Model selection.** `model.pt` is chosen on the select scenes only. Both `final.pt` (unselected)
and `model.pt` (selected) can therefore be reported on the test scenes without bias. Their scores
on the select scenes are not a fair comparison for `model.pt`.

## Commands

The study needs `dataset/onpolicy-smwm-c3/`, the val goals, and an init checkpoint
(`checkpoints/jepa/smwm-c3/model.pt`, or `pretrain.pt`). `scripts/wm_experiments/README.md` lists
the exact files and provides automated suites. The commands below run single strategies by hand.

**Train.** Run from the repository root. Only `--strategy` and its own options differ between
runs:

```bash
COMMON="--data dataset/onpolicy-smwm-c3 --init checkpoints/jepa/smwm-c3/pretrain.pt \
  --goals dataset/goals/scripted-val300-every80/goals.npz --steps 60000 --batch 256 --lr 1e-4 \
  --horizon 16 --seed 0"
M=assignment.training.training.train_wm_strategies

python -m $M --strategy teacher   $COMMON --out runs/wm/teacher
python -m $M --strategy self      $COMMON --out runs/wm/self
python -m $M --strategy scheduled $COMMON --out runs/wm/scheduled-linear --ss-schedule linear
python -m $M --strategy scheduled $COMMON --out runs/wm/scheduled-cosine --ss-schedule cosine
python -m $M --strategy diffusion $COMMON --out runs/wm/diffusion --df-max-level 1.0 --df-pred-level 0.1
```

**Interrupt and continue.** Add `--resume` to the same command:

```bash
python -m $M --strategy self $COMMON --out runs/wm/self --resume
```

**Evaluate.** Score the baselines and all variants on the same held-out test scenes. Results are
never overwritten.

```bash
python -m assignment.training.training.evaluate_wm_strategies \
  --data dataset/onpolicy-smwm-c3 --goals dataset/goals/scripted-val300-every80/goals.npz \
  --model pretrain=checkpoints/jepa/smwm-c3/pretrain.pt \
  --model released=checkpoints/jepa/smwm-c3/model.pt \
  --model teacher=runs/wm/teacher/final.pt --model self=runs/wm/self/final.pt \
  --model ss-linear=runs/wm/scheduled-linear/final.pt --model ss-cosine=runs/wm/scheduled-cosine/final.pt \
  --model diffusion=runs/wm/diffusion/final.pt --pred-level 0 --pred-level 0.1 --pred-level 0.2 \
  --out runs/wm/eval-final.json
```

**Visualize.** Produce figures on the same held-out test scenes. The test-split rules are the same
as for evaluation, the output folder is never overwritten, and there's a limit of 8 models per
run, one fixed color each, in `--model` order:

```bash
python -m assignment.training.training.visualize_wm_strategies \
  --data dataset/onpolicy-smwm-c3 --goals dataset/goals/scripted-val300-every80/goals.npz \
  --model released=checkpoints/jepa/smwm-c3/model.pt --model teacher=runs/wm/teacher/final.pt \
  --model self=runs/wm/self/final.pt --model ss-cosine=runs/wm/scheduled-cosine/final.pt \
  --model diffusion=runs/wm/diffusion/final.pt --model diffusion-full=runs/wm/diffusion-full/final.pt \
  --examples 4 --out runs/wm/figures-test
```

| File | Shows |
|---|---|
| `error_by_horizon.png` | Latent MSE at each of the 16 rollout steps per model, with a 95% bootstrap band over states. This is where exposure bias appears, as error growing with depth. |
| `latent_trajectories.png` | For example states from distinct scenes: the real context, the actual latent path of the truly best candidate (ink), each model's predicted path (colors) and the subgoal, projected onto the first two principal components of the actual latents |
| `ranking_scatter.png` | Every candidate's predicted vs true subgoal distance, z-scored within its state so only the ordering matters, one panel per model, with Spearman ρ and pairwise accuracy |
| `ranking_summary.png` | Pairwise accuracy and top-1 agreement per model with 95% bootstrap intervals over states, against chance |

Each figure has a CSV with its data, and `figures.json` records the scenes, examples, colors and
summary numbers.

**Test on the planner.** Pass a trained world model to the existing planner runner as its world
model. For example, `GoalPlanningAgent(..., world_model='runs/wm/diffusion/final.pt')` keeps the
three-frame policy and swaps only the predictor.

`python -m scripts.wm_experiments.closed_loop check|commands` does two things:

- It verifies that the frozen tensors are bit-identical to the released model.
- It prints the official-evaluator commands for s4a + GoalPlanningAgent with the new world model,
  plus the paired comparison against the released-world-model runs.

**Unit tests:**

```bash
python -m unittest tests.test_wm_strategies -v
```

## On-policy data and the three-frame policy

The released `onpolicy-smwm-c3` shards were collected with the released **single-frame** policy.
Because the encoder is frozen, they are valid training data for every strategy here. But they
don't follow the state distribution of the PR #7 three-frame policy that the planners now use.

`collect_onpolicy.py` used to always give the policy just the current frame, which is wrong for a
three-frame policy. It now builds the same padded history as `LatentPolicyAgent.step`. For
single-frame policies the behavior is identical, and a test checks this. It also accepts
`--noise-scale` (0.5 in the s4a planner runs).

For a final study matched to the planner, collect fresh shards with the three-frame policy (this
needs the simulator and was deliberately not run):

```bash
python -m assignment.training.data.collect_onpolicy \
  --policy assignment/training/shared_data/step-010000.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --noise-scale 0.5 \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --out dataset/onpolicy-c3policy --workers 16 --val-workers 2 --train-scenes 4000
```

Then pass `--data dataset/onpolicy-c3policy` to every training and evaluation command.
