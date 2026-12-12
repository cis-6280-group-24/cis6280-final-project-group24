# World-model study: recovering the Colab runs and finishing on the RTX 5090

Nothing in this document was executed by the assistant that wrote it: no training, evaluation, benchmark, smoke
test, unit test or background process. Every command below is for you to run, one stage at a time. Values marked
**(measured)** come from files in the Colab download or from existing result files; **(estimate)** values are
projections that you should replace with your own measurements.

All commands run from the world-model worktree with the project environment:

```bash
cd ~/projects/cis6280-final-project/.worktrees/wm-strategies      # branch sarah/wm-training-strategies
source ~/projects/cis6280-final-project/.venv/bin/activate         # torch 2.14.0+cu130, matplotlib, psutil, huggingface_hub
export STUDY=runs/wm-local                                          # gitignored; created by the import
export SRC=~/projects/cis6280-final-project/.worktrees/final-eval/assignment/training/training/study-01
```

`dataset/` and `checkpoints/` in this worktree are symlinks to the main checkout (no duplicated data); both are
excluded from git.

---

## 0. Read this first: three findings that change the plan

1. **The download is incomplete.** Only **teacher** has a complete, resumable 1,000-step state. Four more
   (scheduled-cosine, self-combined-1, diffusion, self-hlinear) have 1,000-step weights but a weaker or no recovery state,
   and `self` (the control) and `self-rank` have **no 1,000-step weights at all**.
   Google Drive splits large folder downloads into several ZIP parts; **check Drive for further `study-01-00N.zip`
   parts and your Downloads folder before repeating anything**. `recover import` accepts several sources and merges
   them (identical duplicates are fine, differing bytes are refused).
2. **No fine-tuned variant beats the released model on the selection split.** The step-0 row in every Colab log is the
   released model: h16 MSE 0.0062, regret 0.100, top-1 agreement 0.749, pairwise 0.908. Best 1,000-step results:
   teacher regret 0.108 / h16 0.0080; scheduled-cosine 0.114 / 0.0089; self (control) 0.127 / 0.0090. Teacher forcing
   is the best of the seven, but it is *worse than doing nothing* at 1,000 steps. The extension stage is therefore an
   exploratory bet on the learning curve, not a continuation of an observed gain; `local select` says so explicitly.
3. **A GPU job may be running.** `runs/final_evaluation/s4a_goal16/` contains a `.launch.lock` and a launch folder
   written 16:37 for the *full 900-episode* C run, and `nvidia-smi` showed 3.5 GiB in use. I did not check whether it is
   active (you asked me not to monitor). Do not train, benchmark or run development evaluations on the same GPU while
   a timed closed-loop run is active: it distorts `agent_s`, which is the quantity the 3x rule compares.

---

## 1. Recovered archive: summary

The "archive" is an already extracted folder (no ZIP): `study-01/` with `bench/` (2 Colab benchmark runs),
`smoke/` (2 smoke runs) and `equal-steps/` (7 variant folders). 110 files, 1.8 GB, of which 55 are Windows
`:Zone.Identifier` streams (ignored). **Not present:** `study.json`, `inputs.json`, `source.json`, the M1 export
manifest and its ZIP (they sat in the Drive parent folder or were never written).

What the files prove about the Colab session:

| Item | Value | Source |
|---|---|---|
| GPU | Tesla T4 (sm_75, no TF32 hardware) | `invocation-*.json` |
| Software | torch 2.14.1+cu130, CUDA 13.0, Python 3.13.18 | same |
| Source commit | `ee7d957b1b74394dcf195999e48fd06a6d325cdb` | same |
| Settings | batch 64, seed 0, lr 1e-4, warmup 250, horizon 16, fp32, mmap, test fraction 0.5, eval/save/log 250/50/25, eval chunk 16, 5,000-step schedule, screen 1,000 | `launch.json`, `run-*.json`; all four launch files agree |
| Data | 33,984 train states, 531 shards, K=16 candidates; 2,453 select states / 33 select scenes / 47 test scenes | `run-*.json` |
| Init / data / goals paths | `checkpoints/jepa/smwm-c3/model.pt`, `dataset/onpolicy-smwm-c3`, `dataset/goals/scripted-val300-every80/goals.npz` | `run-*.json` |

`ee7d957` differs from the branch head only in the notebook, docs, Colab requirements and a test (`git diff
ee7d957 bb1d361`): the training and evaluation code is identical, so local runs are code-compatible.

**TF32 (verified in code, not assumed):** `train_wm_strategies.py` and `evaluate_wm_strategies.py` with
`--precision fp32` set `jepa.AMP_OVERRIDE = float32`, `torch.backends.cuda.matmul.allow_tf32 = False` and
`torch.backends.cudnn.allow_tf32 = False`. The study used `--precision fp32`, so TF32 was off on Colab (and a T4
cannot run it anyway). The same code path runs unchanged on the 5090: TF32 stays off.

## 2. Verification of the seven completed screens

Select-split metrics at step 1,000 come from the Colab logs/receipts **(measured)**; step 0 (released) is the same in
every log. "State" = optimizer + scheduler + RNG recovery generation.

| Variant | 1,000-step weights | State available | regret | h16 | agree | pairwise | Class |
|---|---|---|---|---|---|---|---|
| released (step 0) | - | - | 0.1000 | 0.0062 | 0.7489 | 0.9076 | baseline |
| self (control) | **missing** (`model.pt` is step 0) | none | 0.1267 | 0.0090 | 0.7252 | 0.8961 | missing: repeat |
| teacher | in step-1000 state | step 1000 (+950) | 0.1076 | 0.0080 | 0.7391 | 0.9010 | **resumable** |
| scheduled-cosine | `latest.pt` step 1000 | step 950 (receipt rebuilt) | 0.1139 | 0.0089 | 0.7281 | 0.8965 | resumable with 50-step replay |
| self-combined-1 | `latest.pt` step 1000 | step 950 | 0.4156 | 0.0576 | 0.4855 | 0.7850 | resumable with 50-step replay |
| diffusion | `latest.pt` step 1000 | none (receipt, `.pt` lost) | 0.3933 | 0.0512 | 0.5047 | 0.7947 | weights only |
| self-hlinear | `screen.pt` step 1000 | none (receipt, `.pt` lost) | 0.1295 | 0.0097 | 0.7212 | 0.8953 | weights only |
| self-rank | **missing** | none (only `launch.json`) | - | - | - | - | missing: repeat |

Settings check: `recover` recomputes, for every variant, the run-settings dictionary this branch would resolve (the
same comparison `--resume` performs) and requires the checkpoints' recorded `run` to equal it. Any mismatch moves a
file out of the working copy (see below) instead of silently using it.

Ranking-run evidence (self-combined-1 log, measured): ranking loss 2.56 -> 2.77-2.93 (uniform guess over the 15
non-anchor candidates is ln 15 = 2.708, so it ends *worse than uniform*); total gradient norm 47 -> 8-20 against 0.004-0.1
for prediction-only runs (clip = 1.0); prediction MSE h16 in training 0.005 -> 0.05-0.065.

## 3. Missing or damaged files (from the inventory; confirm with step 4)

| Where | Problem | Consequence |
|---|---|---|
| self | no `latest.pt`/`screen.pt`/state/run json/launch json; only `model.pt` (= step 0) and a console log | control weights lost; logged metrics survive |
| self-rank | only `launch.json` | nothing recoverable |
| diffusion, self-hlinear | step-1000 receipt present, its 315 MB `.pt` absent | cannot resume; 1,000-step weights exist |
| scheduled-cosine | step-950 `.pt` present, receipt absent | receipt reconstructed from the file (flagged) |
| teacher | step-950 `.pt` without receipt (step-1000 intact) | receipt reconstructed (flagged), not needed |
| self-combined-1, scheduled-cosine | no step-1000 state | extension replays steps 951-1000 on the 5090 |
| diffusion, self, self-hlinear, self-combined-1 | no `launch.json` for most | rewritten from the (agreeing) study settings |
| study level | `study.json`, `inputs.json`, `source.json`, export manifest | `study.json` rebuilt from the launch files; `inputs.json` is produced by the data download |
| all | 55 `:Zone.Identifier` streams | ignored |

No file failed to load (no truncation detected); missing files are simply absent from the download. A receipt
reconstructed from a `.pt` proves the file is complete and self-consistent, not that it equals the Drive original.

## 4. Environment setup and import

```bash
# 4.1 verbatim read-only backup of the download (never touched again)
mkdir -p ~/backups && cp -a "$SRC" ~/backups/colab-study-01-original && chmod -R a-w ~/backups/colab-study-01-original

# 4.2 read-only inventory (loads checkpoints, writes nothing but the optional JSON)
python -m scripts.wm_experiments.recover inventory "$SRC"

# 4.3 import into a NEW study root. Add every further Drive part as another source argument BEFORE importing.
python -m scripts.wm_experiments.recover import "$SRC" --root $STUDY
#   $STUDY/colab-original/   read-only pristine copy + sha256 manifest      (the study the Colab run produced)
#   $STUDY/equal-steps/<v>/  working copies (training resumes/writes here)  $STUDY/study.json  $STUDY/recovery/
#   If you later find more Drive parts, re-run into a different root (e.g. runs/wm-local-2); an existing root is never merged.

# 4.4 training data: ONE download is unavoidable (the on-policy shards are not on this machine)
#     6.14 GiB compressed (measured, HF metadata), pinned revision 3709e87e..., 937 GB free here. The released model and
#     goals are NOT downloaded: their SHA256 already match the pins (26590118...21aa, 806baf20...a965, measured).
python -m scripts.wm_experiments.colab download --root $STUDY
python -m scripts.wm_experiments.local verify-data --root $STUDY      # same 531 shards / 33,984 states as Colab
python -m scripts.wm_experiments.local status --root $STUDY
```

The `inputs.json` written by `download` pins the *current* upstream revision; the Colab-time pin was never saved, so
equality of the shard set is established by `verify-data` (names and state counts equal the Colab `run-*.json`), not
by hashes.

Storage and equivalence: sampling indices are drawn on the compute device with the run's generator for every
`--data-device`, shards are concatenated in the same sorted order, and `data_device` is not part of the resume check.
Mmap, CPU and GPU storage therefore give identical batches. Verify it on your files (does not train):

```bash
python -m scripts.wm_experiments.bench_concurrency verify-storage --root $STUDY      # 200 batches, mmap vs GPU, bit-identical
```

`--data-device gpu` is the fast single-job choice (train tensors are 5.19 GiB, measured). It is applied per invocation
and recorded in `invocation-*.json`; `study.json`/`launch.json` keep `mmap` as recovered.

## 5. Optional memory and throughput benchmark (manual; ~minutes)

```bash
python -m scripts.wm_experiments.bench_concurrency concurrency --root $STUDY --levels 1 2 3 4 \
    --variants self teacher scheduled-cosine --seconds 90 --data-device mmap
python -m scripts.wm_experiments.bench_concurrency concurrency --root $STUDY --levels 1 2 3 \
    --variants self teacher scheduled-cosine --seconds 90 --data-device gpu
# result: $STUDY/bench-local/concurrency-<device>-*/bench-concurrency.json  (pass it as --bench below)
```

Each level runs N real training steps concurrently behind a barrier (nothing is saved into any study folder) and
reports aggregate predictor-windows/s, per-process s/step and summed peak VRAM; the recommended level is the smallest one
within 5 % of the best that fits in 90 % of VRAM. More processes help only while the GPU is not already saturated by
one; the benchmark measures that rather than assuming it. With GPU storage each process holds its own 5.19 GiB copy,
mmap shares the OS page cache (48 GB RAM available). Do not run it while a timed evaluation uses the GPU.

## 6-7. Remaining screening batches

Skipping completed variants, resuming interrupted ones, the fixed 5,000-step schedule and the 1,000-step stop are the
unchanged `colab.run_variants` logic. Each command stops when its variants finish and never starts another batch.

```bash
# Batch 0 - NOT in your list: repeats only what the download lost (self control + self-rank). Run first; the self
# control is required by every comparison and by the extension stage.
python -m scripts.wm_experiments.local run --root $STUDY --batch-id 0 --data-device gpu

# Batch 3: scheduled-const50, scheduled-sigmoid, diffusion-full
python -m scripts.wm_experiments.local run --root $STUDY --batch-id 3 --data-device gpu

# Batch 4: self-hfinal, teacher-hlinear, self-combined-0.1, self-combined-pairwise, teacher-combined-1
python -m scripts.wm_experiments.local run --root $STUDY --batch-id 4 --data-device gpu

# individual variants / concurrent variants (guarded: refuses combinations that cannot fit)
python -m scripts.wm_experiments.local run --root $STUDY --variants self-hfinal teacher-hlinear --jobs 2 --data-device mmap
python -m scripts.wm_experiments.local run --root $STUDY --batch-id 4 --jobs 2 --data-device mmap --bench $STUDY/bench-local/<run>/bench-concurrency.json
```

Variants never repeated by these commands: teacher, scheduled-cosine, diffusion, self-combined-1, self-hlinear (a run
of `--batch-id 1/2` is not offered). A training or evaluation error stops that command; rerunning it resumes.

## 8-9. Evaluate all 15 + the released model, then consolidate

`colab evaluate` always includes the released model (`released`) and `self`, writes into a fresh timestamped folder
with `inputs.json` holding every checkpoint's SHA256, and runs on the selection split. Nothing old is reused.

```bash
python -m scripts.wm_experiments.colab evaluate --root $STUDY --split select --which screen --data-device gpu
R=$(ls -d $STUDY/reports/equal-steps-screen-select-* | tail -1)
python -m scripts.wm_experiments.consolidate --root $STUDY --report $R/metrics.json
```

Outputs in `$STUDY/report/<timestamp>/`: `tables/screening_equal_steps.csv|md` (h1, h4, h16, mean, top-1 agreement,
pairwise, regret, differences to released and to self, best logged step, training seconds, windows/step, relative cost,
`hardware`, `screen_origin`), `*_per_step_mse.csv` (16 steps), `*_selection_over_training.csv`, `*_training_curves.csv`;
`figures/*_screening_metrics.png`, `*_per_step_mse.png`, `*_selection_over_training.png`, `*_training_curves.png`,
`*_ranking_diagnosis.png` (each has its CSV).

How GPUs are distinguished: marker = hardware (circle T4, square 5090, diamond T4+5090), colour = strategy family,
dashed line = released model. A variant whose weights came from Colab is `T4`; one retrained here is `5090`; one that
was resumed across machines is `T4+5090`; `screen_origin` says which GPU produced the 1,000-step weights.
**Equal-step comparison** = every row at 1,000 steps (the main table). **Equal-compute** tables exist only if you
create `equal-compute-<GPU>` groups (`colab run --budget compute` needs a benchmark taken on that same GPU) and are
written separately per GPU; training seconds are never compared across GPUs, and T4 seconds are context only.
The `self` and `self-rank` rows will be `5090` (repeated here), the others mostly `T4`: the 5090-trained control is
compared with T4-trained variants at equal steps, which is valid for step count but carries cross-GPU numerical
differences (section 16).

## 10. Why the ranking objectives hurt (analysis; nothing was changed)

Evidence from the logs (above) and the code (`wm_strategies.candidate_ranking`):

* **Training target is not the evaluation target.** Train shards carry no subgoal, so the ranking target is the distance
  of each candidate's true final latent to an *anchor*: the final latent of another random candidate of the same state.
  Evaluation (agree/pairwise/regret) ranks by distance to the real subgoal. Optimising anchor-similarity is a different
  task: it rewards predicting the endpoint geometry, not progress toward a subgoal.
* **Scale dominance.** Total gradient norm was 10-47 for combined-1 against 0.004-0.1 elsewhere. With rank weight 1 the
  ranking term supplies essentially all of the update, so the prediction loss that keeps the dynamics accurate is
  ignored (Adam then renormalises the combined gradient).
* **The ranking loss did not improve.** It rose from 2.56 to 2.8-2.9 (uniform = 2.708) while prediction error grew 10x:
  the objective is both noisy (16 states x 15 candidates per step, a fresh random anchor each step) and unstable, so the
  predictor's open-loop dynamics were damaged, not refined. Because encoder and projector are frozen, the latent *space*
  cannot move; what degraded is the predictor (rollout MSE at h1 0.0018 -> 0.0082).
* **Not a confirmed bug**, but a design weakness. `ranking_loss` divides predicted *and* true costs by the true cost std
  (detached), so the loss rewards a predicted cost *scale* that need not be calibrated; a defect in this could add to the
  instability and is checked below.

Affected completed runs: self-combined-1 and (lost) self-rank; the pending combined/pairwise variants share the target
and scaling, so their negative results would carry the same caveat. Run the diagnostics once the data is local:

```bash
python -m scripts.wm_experiments.ranking_diagnostics --out $STUDY/diagnostics/ranking.json \
    --checkpoint $STUDY/equal-steps/self-combined-1/screen.pt
```

It reports (1) Spearman / top-1 agreement between anchor-based and subgoal-based orderings on val states, (2) the
achievable ListNet loss against ln 15, (3) released-model prediction vs ranking loss magnitudes, (4) per-term gradient
norms, their ratio and cosine, (5) the checkpoint's prediction drift from the released model. **Proposed separate corrected
experiment (not added to the registry):** ranking weight chosen so the two gradient norms are comparable (or
gradient-normalised terms), a target that does not depend on a random anchor, and the prediction loss kept at weight 1.
Define it as a *new* variant name after the diagnostics, never by editing `self-combined-1`.

## 11. Extending to 5,000 steps

```bash
python -m scripts.wm_experiments.local select --root $STUDY --report $R/metrics.json --write   # recommendation + warnings
# manual override instead:  ... select --report $R/metrics.json --override teacher scheduled-cosine --write
python -m scripts.wm_experiments.local extend --root $STUDY --selection $STUDY/selection.json --data-device gpu
python -m scripts.wm_experiments.local extend --root $STUDY --variants teacher --data-device gpu     # one variant (+ self)
python -m scripts.wm_experiments.local extend --root $STUDY --variants all --jobs 2 --data-device mmap  # optional, NOT default
```

`select` refuses a report whose checkpoints changed since it was written (stale) and refuses the test split. It ranks
by regret (double weight), mean MSE and pairwise accuracy among variants that are extendable and affordable, and keeps
`self` as the control exactly once. Extension restores optimizer, scheduler, three generators and the Python/NumPy/CUDA
RNG from the newest valid generation, keeps the 5,000-step cosine LR and scheduled-sampling schedule (the step counter
is part of the state; `steps` is part of the run check, so a different length is refused) and never restarts at step 0.
`extend` refuses variants without a recovery state instead of resetting anything: **diffusion and self-hlinear cannot
be extended from saved state**; scheduled-cosine and self-combined-1 replay steps 951-1000 on the 5090 first (then they
are `T4+5090` variants); teacher continues exactly from step 1,000. Repeating a weights-only variant from scratch to
5,000 steps (new folder, `--budget` machinery) is possible but is a new 5090 experiment.

Closed-loop screening of 1,000-step checkpoints needs no extension: use section 13 on `equal-steps/<v>/screen.pt` first.

## 12. Reserved offline test evaluation (only after the selection is frozen)

```bash
python -m scripts.wm_experiments.colab evaluate --root $STUDY --split test --which final --variants teacher scheduled-cosine <third> --data-device gpu
```

`self` (control) and `released` are always included. The folder contains `metrics.json/csv` (per-horizon MSE h1..h16,
agreement, pairwise accuracy, regret) and `figures-*`: `error_by_horizon.png` (curves with bootstrap bands),
`latent_trajectories.png` (predicted vs actual), `ranking_scatter.png`, `ranking_summary.png`, each with a CSV. The
folder name is timestamped and `inputs.json` records the checkpoint hashes, so a changed checkpoint can never silently
reuse an old report. **This split must not be used to choose strategies or hyperparameters.** It is a scene-disjoint
partition of the released validation shards, **not** the instructor's held-out robotic stacking scenes.

## 13. Small closed-loop comparisons (development only)

C development result: **found** `runs/dev_eval/c64-orig-wm/` (written 17:14): 64 scenes, sample seed 0, released world
model, mean peak boxes 2.406, success 15.6 %, wall 2,033 s **(measured)**. Verify, do not rerun:

```bash
OFF=~/projects/cis6280-final-project/runs
python -m scripts.wm_experiments.dev_closed_loop verify --report $OFF/dev_eval/c64-orig-wm/*.json \
    --a $OFF/final_evaluation/official_planner/*n300-h1795.json --b $OFF/final_evaluation/s4a_policy/*n300-h1795.json
```

(If it reports problems, the command to regenerate it is `dev_closed_loop commands --candidate checkpoints/jepa/smwm-c3/model.pt --name c64-orig-wm`;
the same command with `--candidate <fine-tuned screen.pt>` prints the development evaluation of a 1,000-step model.)

```bash
# print the evaluator command (checks frozen encoder/projector, loader and rollout cost first)
python -m scripts.wm_experiments.closed_loop check $STUDY/equal-steps/teacher/screen.pt
python -m scripts.wm_experiments.dev_closed_loop commands --candidate $STUDY/equal-steps/teacher/screen.pt --name teacher1k
# run the printed command from the final-eval worktree (it has assets/sharpa); same --workers 10 as A/B/C, GPU otherwise idle
cd ~/projects/cis6280-final-project/.worktrees/final-eval && <printed command> ; cd -

python -m scripts.wm_experiments.dev_closed_loop analyze teacher1k=$OFF/dev_eval/teacher1k-n64-s100000/*.json \
    --c $OFF/dev_eval/c64-orig-wm/*.json --b $OFF/final_evaluation/s4a_policy/*n300-h1795.json \
    --a $OFF/final_evaluation/official_planner/*n300-h1795.json --out $STUDY/closed-loop/teacher1k
```

Fixed by construction: s4a policy, noise scale 0.5, 16 candidates, generate 16, execute 1, tau 0.25, scenes
100000-100063, sample seed 0, horizon 1795, target 4; only `--world-model` changes (the A/B reports are restricted to the
same 64 episodes automatically). `analyze` reports mean peak boxes, full-stack success, fraction reaching 1-4 boxes,
final stable stack size, ground-fall episode frequency, mean `agent_s`, the paired mean difference with a 10,000-resample
paired 95 % bootstrap CI and win/tie/loss versus C (the world-model effect), B (the ranking effect) and A, and the compute
ratio against A on the *same episodes* (and against A's full 900-episode mean). Development reports go to
`runs/dev_eval/`, never `runs/final_evaluation/`. Promising 5,000-step checkpoints use the same commands with
`final.pt`. Do **not** run 900-episode evaluations per variant.

Compatibility checks performed by `closed_loop check` (before any evaluation): encoder, projector and pixel statistics
are bit-identical to the released model (so the s4a policy's `z_mean/z_std`, the goal latents and the planner see the same
latent space); the checkpoint loads with the existing `load_model`; configs agree on every shared field; and the planner's
rollout cost is reported. The planner calls the checkpoint's own predictor through `StackJEPA.rollout`; noise-conditioned
checkpoints load only on this branch (or after `closed_loop export`). `diffusion-full` multiplies world-model calls by 10
per rollout step: `select` excludes it by default and `check` warns; measure `agent_s` before spending more than a 64-scene
run on it. The agent receives only frames and goals; the evaluator, scenes, seeds and scoring are untouched.

## 14. Optional planner experiments with the improved world model

Only after a world model is chosen. Same policy, scenes and seed; the control is best-of-16 with the same world model.

```bash
python -m scripts.wm_experiments.dev_closed_loop commands --candidate <best>.pt --name best --planners
```

prints best-of-32, elite (4 + 4x4), sequential scoring and noise-MPPI (settings copied from `final_evaluation/configs.py`).
Known cost evidence before running: elite32 ~2.7x and noise-MPPI ~4.7x the agent_s of s4a-goal16 (not of A), so the 3x rule
is likely violated for MPPI; best-of-32 is unmeasured; sequential is ~1.03x. Prioritise sequential and best-of-32.
**Confirmation on unused scenes:** repeat the chosen configuration and its control with `--start-seed 100064` (scenes
100064-100127), which are inside the official A/B reports so pairing still works; do not use scenes 100000-100063 to confirm
a choice made on them.

## 15. Official validation and held-out evaluation

```bash
cd ~/projects/cis6280-final-project/.worktrees/final-eval
python -m scripts.final_evaluation.launch run --config s4a_goal16 --world-model <absolute path to chosen portable .pt> \
    --allow-hash-mismatch --out-root runs/final_evaluation_wm/<name> --workers 10
```

(900 episodes: 300 scenes x sample seeds 0, 2, 3, horizon 1795, target 4; the launcher passes the official flags, records
SHA256s and applies the same-GPU timing lock; A took ~2.65 h per seed on this machine, ~8 h total **(measured)**.)
Compute rule: mean `agent_s` of the new C run / mean `agent_s` of A on the same GPU and worker count must be <= 3.
Training-track evidence: Experiment A (with vs without WM ranking) = C vs B with the chosen WM; Experiment B = one row per
changed stage (world model; planner if changed) with its paired comparison.

Freezing for submission (by Dec 14): commit the code, record each checkpoint's SHA256 (`closed_loop check` prints it),
`closed_loop export` any noise-conditioned checkpoint into the portable format, and keep the checkpoints (73 MB each)
somewhere the instructors can fetch; they are not committed to git. The Dec-15 held-out command, `goals.npz` and baseline
are not known yet and nothing here assumes them: when released, run the frozen commit with sample seeds 0, 2, 3 and submit the
original JSON files. No simulator state, scene-specific constants or seed-derived shortcuts are introduced anywhere in this
tooling; scenes, seeds, horizon, target count and metric are never edited.

## 16. Runtime and memory

| Stage | Memory | Time | Basis |
|---|---|---|---|
| Import + inventory | 4 GB RAM (loads 315 MB states) | minutes | estimate |
| Data download | 6.14 GiB disk (+ ~5.2 GiB mmap cache, + val) | link-speed bound | measured size |
| Light variant, 1,000 steps (self, teacher, scheduled, hlinear, hfinal, diffusion*) | 1.3-1.6 GiB peak + 5.19 GiB data | T4: 195-430 s (measured); 5090: **~1-3 min (estimate, 2-4x faster)** | T4 `bench.json`, Colab logs |
| Ranking variants (combined-0.1/1/pairwise, teacher-combined-1, self-rank) | 4.5-5.6 GiB peak + 5.19 GiB data | T4: 790-1,215 s (measured); 5090: **~4-8 min (estimate)** | same |
| Batch 0 (self, self-rank) | as above | T4-equivalent 19 min; 5090 ~5-10 min (estimate) | |
| Batch 3 | 6.5-6.8 GiB per process | T4-equivalent 12 min; 5090 ~3-6 min (estimate) | |
| Batch 4 | 6.5-10.8 GiB per process | T4-equivalent 58 min; 5090 ~15-30 min (estimate) | |
| Select-split evaluation, 16 models | a few GiB | not measured | |
| Extension, 4,000 more steps | as above | 4x the 1,000-step time (estimate), e.g. teacher ~4-12 min | |
| C development eval, 64 episodes | 10 workers | 34 min (measured, released WM) | `c64-orig-wm` |
| Official C, 900 episodes | 10 workers | ~8 h (measured for A) | final-eval logs |

\* diffusion-full costs the same to *train* as diffusion but 10x in the planner. T4 numbers are context only and are not
comparable with 5090 numbers; replace the 5090 estimates with the benchmark of section 5. Concurrency estimate from the
measured footprints: with GPU storage up to ~4 light jobs or ~2 ranking jobs fit in 32 GB; with mmap the data is shared
and the limit is compute and CPU, which the benchmark decides.

## 17. Compatibility, implementation concerns and scientific limits

* **Code compatibility:** identical training/evaluation code to the Colab commit; the importer verifies each checkpoint's
  recorded run settings against this branch's resolution before using it.
* **Cross-GPU reproducibility:** states restore on any CUDA device (RNG states are plain tensors), but results will not be
  bit-identical: Colab ran torch 2.14.1/Python 3.13 on a T4, local is torch 2.14.0/Python 3.12 on a 5090 (different
  kernels and reduction order, fp32 without TF32 on both). Expect small trajectory differences after resuming; the
  50-step replays and the 5090-repeated `self` control are therefore not identical to what a T4 would have produced.
  The control being re-run locally while most variants are T4 is the main equal-step caveat.
* **Mixed provenance** is recorded per variant (`provenance.json`, `invocation-*.json`) and drives the labels in every table.
* **`model.pt` is not a trained model here:** it tracks the best select regret, which is step 0 (the released model) for
  every variant; use `screen.pt`/`final.pt`.
* **Selection split noise:** 2,453 states from 33 scenes (scene-clustered), so regret differences of ~0.01 (teacher vs
  scheduled-cosine) are probably within noise; the fresh-report CSVs let you bootstrap over scenes if needed.
* **Fine-tuning vs release:** the released model already is the product of on-policy self-forcing training; extra training at
  batch 64 / lr 1e-4 degrades it at 1,000 steps (even the self control). Gains, if any, must be demonstrated in closed loop.
* **`study-01` sits untracked inside the final-eval worktree.** Leave it (it is backed up), but do not `git add -A` there.
* **Not done / out of scope:** nothing was run, so every claim about 5090 speed, memory with concurrency, storage equivalence on
  your data, and the ranking diagnosis is untested until you run the commands above.
