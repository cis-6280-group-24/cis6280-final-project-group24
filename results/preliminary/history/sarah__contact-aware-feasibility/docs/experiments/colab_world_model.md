# Free Colab world-model study

[Open notebook in Colab](https://colab.research.google.com/github/cis-6280-group-24/cis6280-final-project-group24/blob/sarah/wm-training-strategies/assignment/training/colab_world_model.ipynb).
If the private GitHub link cannot open, download the notebook while signed into GitHub, then
use **File → Upload notebook**. Opening the notebook and authenticating its clone are separate.

**Implementation only:** no training, evaluation, downloads, benchmarks, smoke tests or unit
tests were executed. Existing planner jobs were not inspected or changed.

## Begin Batch 1

1. Select a **free T4 GPU** runtime. Do not purchase compute. If free capacity is unavailable,
   return later. [Colab FAQ](https://research.google.com/colaboratory/faq.html).
2. Add a Colab Secret named **GITHUB_TOKEN**, with notebook access enabled: a fine-grained
   GitHub token with read-only **Contents** access to this private repository. Approve
   organization access/SSO if required. Never paste the token in cells, URLs, or outputs.
3. Run **A1**. Set ENABLE_MANUAL_ACTIONS=True and rerun A1 when ready. Choose a unique Drive
   ROOT. Leave batch 64, FP32, seed 0 and the other shared settings unchanged.
4. Run **B1, B2, B3, B4**: mount Drive, clone, install minimal dependencies, inspect hardware.
   The source commit is pinned in source.json and restored in future sessions.
5. Run **C1**, type **DOWNLOAD**; run **C2** for the exact header-only memory/disk inventory.
6. Recommended manual checks: **D1**, type **SMOKE**; **E1**, type **BENCHMARK**; **E3** shows
   duration estimates. E2 (BENCHMARK-ALL) is optional.
7. Run **F1**, type **BATCH-1**. It runs self, teacher, scheduled-cosine and diffusion,
   sequentially, to 1,000 steps each, then returns.
8. Rerun **STATUS**, or **J1** (SELECT-EVAL) for fresh reports. Manually choose another batch
   or M1 (EXPORT). Nothing automatically chooses or launches the next batch.

Every training, evaluation, benchmark and smoke cell requires the default-off flag AND fresh
action-specific typed confirmation. Enter skips. No authorization is cached between calls.
Run All cannot silently launch the study, even after enabling manual actions. Downloads and
export also have their own gates. There are no background jobs, keep-alives, continuous
monitors, automatic transfers or checks of 5090 availability.

A batch uses blocking foreground subprocesses. Detailed output goes to unique Drive console
logs; after each variant the notebook prints committed metrics and training time. A failure
stops the batch. Inspect its log manually and rerun the same cell after resolving it.

## Batches and scientific settings

| Cell | Batch | Variants |
|---|---|---|
| F1 | 1 | self, teacher, scheduled-cosine, diffusion |
| G1 | 2 | self-combined-1, self-hlinear, self-rank |
| H1 | 3 | scheduled-const50, scheduled-sigmoid, diffusion-full |
| I1 | 4 | self-hfinal, teacher-hlinear, self-combined-0.1, self-combined-pairwise, teacher-combined-1 |
| K1 | 5 | Explicit J2 selections plus self; resume to 5,000 |
| I2 | Optional | One explicitly selected variant |
| N1 | Optional | All 15 screens, explicit FULL-SCREEN confirmation |
| N2 | Optional | Explicit equal-compute subset and phase |

Defaults: batch 64, seed 0, LR 1e-4, weight decay 1e-3, warmup 250, horizon 16, FP32,
mmap storage, test fraction 0.5, evaluation every 250 steps, save every 50, log every 25,
evaluation chunk 16 states. Ranking retains 16 states × 16 candidates. Definitions come
directly from suites.py, preserving all existing objectives.

Every screen uses --steps 5000 --stop-at 1000, retaining the branch's cosine LR schedule and
scheduled-sampling ramp. Extension changes only the stopping point and restores optimizer,
scheduler and RNG state. All variants initialize from released jepa/smwm-c3/model.pt, not
pretrain.pt. The existing trainer freezes encoder, projector and pixel statistics. Architecture,
latent space, splits and policy compatibility remain unchanged; diffusion keeps the branch's
existing noise-conditioning modules.

The scene-hash select/test split is unchanged. Only select scenes are scored during training.
model.pt tracks best selection regret. This offline test is a scene-disjoint partition of
released validation shards, distinct from official closed-loop evaluation. Train/val overlap
is refused. Same-step comparisons across ranking objectives are not equal-FLOP comparisons.

study.json locks settings, including for completed runs. Different settings require a NEW
study root. Do not edit saved configuration to force a resume. Preserve batch, seed, LR,
precision, initialization and schedules across comparable runs.

## Dependencies, downloads and memory

B2 uses an ephemeral askpass helper and child environment. No credential-bearing URL, Git
config, token file on Drive, or token output is created. The token reference is cleared afterward.

B3 constrains only installed PyTorch-family, NVIDIA CUDA, Triton and NumPy versions,
normalizing package names and selecting one version per name. It installs Hugging Face/plotting/psutil
requirements, then installs the project editable with --no-deps --no-build-isolation.
It preserves existing torch/numpy/CUDA and does not run setup.sh or either lockfile.
An incompatible runtime fails dependency resolution rather than replacing working CUDA.
A recent compatible torch and setuptools backend are assumed.

Colab can expose multiple distribution metadata entries for a package. Pinning every entry
previously produced contradictory packaging==24.0 and packaging==26.4 requirements. B3 now
leaves unrelated packages out of the constraints and deduplicates the protected stack. It also
captures and prints pip output before raising an error. For an already-uploaded notebook,
replace only B3 with the corrected cell; no re-clone, runtime reset or data download is needed.
The package snapshot is checked after setup even when a pip command fails.

T4 lacks native BF16. The notebook forces FP32 for training, goal encoding and evaluation.
FP16 training is deliberately not enabled without gradient scaling. Explicit FP32 disables
CUDA matmul/cuDNN TF32 on the 5090 too. Existing auto CUDA paths remain available elsewhere.

Only these pinned artifacts are downloaded:

- YongYong/cis6280-stack-datasets-v2: onpolicy-smwm-c3/train-r*.npz, val-r*.npz,
  and goals/scripted-val300-every80/goals.npz.
- YongYong/cis6280-stack-world-models-v2: jepa/smwm-c3/model.pt.

The helper records upstream commits and complete LFS SHA256 values in inputs.json before
downloading. It cross-checks the model 26590118…21aa and goals 806baf20…a965 identities already
documented on this branch. Every file is verified on restart and before runs. Missing upstream
hash metadata, changed releases, unexpected shards or wrong hashes stop the workflow.
No raw datasets, simulator assets, policy checkpoints or derived policy-training caches are needed.

The eager loader can transiently require 2–3× uncompressed training bytes in RAM before GPU
transfer or host pinning. Compressed file sizes do not establish fit. Artifacts were not accessed
or downloaded to measure this during implementation. C2 reads NPY headers and reports exact
uncompressed train/val bytes, states, largest member, available RAM and free disk on your runtime.
For a conservative 12-GiB host / advertised 16-GB GPU planning envelope, do not assume the
eager loader fits: B4/C2 report the actual runtime limits and expanded sizes.
GPU storage also needs weights, Adam states and activations; CPU storage needs enough host RAM
for eager concatenation and pinning. Choose cpu/gpu only with measured headroom and a new study.

Default mmap streams one NPZ member to disk at a time and copies bounded chunks into local
memory-mapped NPY arrays. A completion marker and directory rename publish each cache. No full
shard is decompressed into RAM. Copy-on-write maps keep only sampled minibatches on CUDA.
The original sampler still draws identical global state/candidate indices with the same
compute-device RNG. Unequal shards are not sampled uniformly by shard. Ranking sampling is
unchanged. Validation subsets materialize only requested chunks. Large goal-frame arrays are also
streamed to local mappings and read per scene; C2 reports their expanded disk size.

Disk needs compressed files + uncompressed caches + the largest NPY member + headroom.
Construction checks free disk. OS page cache is evictable; mmap random access can be slower.
Caches stay on ephemeral local disk and are excluded from exports. A killed build can leave
local .building-* directories; use a fresh runtime or remove only those scratch directories
manually when no training is active.

E1 tests batch 64/128/256 on five representative objectives, with 3 warmup + 5 measured steps.
E2 covers all 15. The smallest common tested batch with 20% reserved-memory headroom is
recommended; this is not proof the full validation fits. Start conservatively at 64 and inspect
D1/E1 before scientific runs. Ranking-only retains its fixed 16×16 workload at every batch size.
The benchmark uses a throwaway model copy, excludes full validation, and omits cache construction
from step timing. C2 and D1 complement its memory estimate.

Estimates are measured seconds/step × 1,000 for screen, × 4,000 for extension. E3 totals batches
with complete measurements and marks others unknown. No durations are claimed in advance.
Add scoring, Drive I/O, cache setup and disconnections to training-time estimates.

## Persistent checkpoints and recovery

All outputs live directly under Drive ROOT:

- launch.json, unique invocation/hardware/source records and resolved trainer configurations.
- Unique train-log-*.jsonl and console-*.log files for every attempt.
- Two committed resume/step-<step>-<uuid>.pt generations with SHA256 JSON receipts.
- Atomic rolling latest.pt and best-selection model.pt; immutable screen.pt and final.pt.
- Benchmark points, selection decisions, raw reports, plots and CSVs.

Each recovery state contains model, Adam, LR scheduler, CPU/CUDA/Python/numpy RNGs, the three
sampling generators, best regret, selection metrics, training seconds and committed best/latest
model snapshots. Temporary files are flushed/fsynced and replaced; a receipt commits the state
only after the tensor file is complete. Files lacking receipts are ignored. A corrupt newest
generation falls back to the previous verified one. Both failing is a blocker, never a silent
restart. Best/latest snapshots restore from the same committed generation as the optimizer.
Only after a new generation commits are generations older than the retained two removed.

Completed screens/finals/reports are never overwritten. If a completed endpoint is ahead of the
last recoverable training state, the launcher stops and requires restoring a matching generation
or export rather than retraining over that valid endpoint. Rolling recovery and best/latest
artifacts intentionally advance. Saving every 50 steps normally loses at most 49 steps; recovery
to the preceding generation can lose another interval. Set save frequency before the study.

Drive FUSE and remote sync are not a transactional filesystem. Flush/fsync/rename cannot
guarantee remote durability during a disconnect. Keep both generations, wait for sync, and leave
quota for all variants plus one archive copy. Killed writes may leave uncommitted payloads;
clean those manually only when nothing is active.

After reconnecting, rerun A–C and the same batch. Completed variants skip; interrupted ones
resume. STATUS uses verified committed state, not the largest log step, and labels the selection
metric's own step. Unique logs retain uncommitted/replayed attempt rows; do not treat those rows
as independent samples or authoritative committed progress.

## Evaluation and figures

J1 evaluates any completed screens on select, comparing released and completed self control
plus other available variants. Missing variants are printed. J2 saves an explicit extension
decision; K1 adds self. Use select only for decisions.

L1 requires explicit final names. selected evaluates the best-selection checkpoint of each
completed extension; final compares endpoints. Freeze this choice before opening reserved test.
Each invocation creates a fresh timestamp/UUID directory and hashes its model inputs, avoiding
stale reports after additional variants finish.

Reports contain metrics.json, metrics.md, metrics.csv, per-step MSE, h1/h4/h16/mean,
top-1 agreement (agree), pairwise accuracy (pairwise), and normalized regret (regret, in per-state
true-cost-standard-deviation units). Figure groups cover released + up to seven variants each:
error curves, latent PCA trajectories, ranking scatterplots and ranking summaries with raw
CSVs and JSON metadata. Export includes every report.

## Transfer to Ubuntu/WSL and RTX 5090

M1 exports only after the foreground cell stops. Download the ZIP and its .zip.sha256.json
sidecar manually from Drive. It contains checkpoints, all training state, configs, logs, reports
and an internal per-file SHA256 manifest; no data, caches or credentials.

Create a separate checkout. These are exact commands for YOU to run manually; replace the
archive filename and activate your existing 5090-compatible Python/PyTorch environment:

    cd ~/projects
    git clone --single-branch --branch sarah/wm-training-strategies https://github.com/cis-6280-group-24/cis6280-final-project-group24.git wm-colab-resume
    cd wm-colab-resume
    # Activate your existing compatible Python/PyTorch environment here.
    export WM_ARCHIVE="/mnt/c/Users/sarah/Downloads/REPLACE-WITH-EXPORTED.zip"
    python - <<'PY'
    import hashlib, json, os
    from pathlib import Path
    p = Path(os.environ["WM_ARCHIVE"])
    expected = json.loads(p.with_suffix(".zip.sha256.json").read_text())["sha256"]
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    assert h.hexdigest() == expected, "Archive checksum mismatch"
    PY
    WM_SOURCE_COMMIT=$(python -c 'import json,os,zipfile; z=zipfile.ZipFile(os.environ["WM_ARCHIVE"]); print(json.loads(z.read("study/source.json"))["commit"])')
    git fetch origin "$WM_SOURCE_COMMIT"
    git checkout --detach "$WM_SOURCE_COMMIT"
    python -m pip freeze > /tmp/wm-resume-constraints.txt
    python -m pip install -c /tmp/wm-resume-constraints.txt -r scripts/wm_experiments/colab_requirements.txt
    python -m pip install --no-deps --no-build-isolation -e .
    python -m scripts.wm_experiments.colab import --archive "$WM_ARCHIVE" --root runs/colab-import-01
    export WM_STUDY="$PWD/runs/colab-import-01/study"
    python -m scripts.wm_experiments.colab download --root "$WM_STUDY"
    python -m scripts.wm_experiments.colab status --root "$WM_STUDY"

Import refuses an existing destination and verifies every internal hash. Download fetches only
missing manifest-pinned inputs and verifies existing ones. You can instead copy the exact inputs
to their original repository-relative paths; local caches rebuild automatically. Do not edit
data paths in study.json or checkpoints to force compatibility.

Then choose ONE action; these are independent examples, not a script to execute wholesale:

    # Resume/skip the core batch:
    python -m scripts.wm_experiments.colab run --root "$WM_STUDY" --batch-id 1
    # OR start a new batch while preserving completed Colab experiments:
    python -m scripts.wm_experiments.colab run --root "$WM_STUDY" --batch-id 2
    # OR extend an explicit variant plus self:
    python -m scripts.wm_experiments.colab run --root "$WM_STUDY" --phase extend --variants self-combined-1
    # Fresh selection report:
    python -m scripts.wm_experiments.colab evaluate --root "$WM_STUDY" --split select --which screen
    # Reserved final test, only after selection decisions:
    python -m scripts.wm_experiments.colab evaluate --root "$WM_STUDY" --split test --which selected --variants self-combined-1

Recovery loads on CPU, then model and optimizer load_state_dict move state to the model's CUDA
device. CPU RNG and CUDA generator states restore from CPU byte tensors; global CUDA RNG restores
on the current CUDA device. Python/numpy states are included. No old CUDA ordinal is required.

**Numerical limitation:** restoring RNG does not promise bitwise equality across architectures,
torch/CUDA versions, kernels or reductions. Do not silently reseed incompatible RNG state:
investigate failures. Keep software versions close without breaking the working 5090 stack.
Record migrated runs as mixed-hardware; every invocation logs GPU and versions. This path has
not been executed on either GPU.

## Equal compute and closed-loop hand-off

N2 fixes step counts from self's measured training-time budget and the per-variant benchmark.
It requires identical hardware/software/config and records benchmark SHA256. T4 timings cannot
launch/resume 5090 equal-compute runs. On 5090 benchmark again manually:

    python -m scripts.wm_experiments.colab bench --root "$WM_STUDY" --variants self teacher scheduled-cosine diffusion
    python -m scripts.wm_experiments.colab run --root "$WM_STUDY" --budget compute --benchmark "$WM_STUDY/bench/REPLACE/bench.json" --variants self teacher scheduled-cosine diffusion

Groups are equal-compute-<GPU-name>. Changed benchmark in an existing group is refused; use a
new study root for a new timing protocol on the same GPU. This is approximate equal training
wall-time, excluding evaluation and I/O, not equal FLOPs. N3/CLI --group evaluates these groups.

s4a is local-only and never downloaded on Colab. These helpers check compatibility and print
official evaluation commands WITHOUT running them:

    python -m scripts.wm_experiments.closed_loop check "$WM_STUDY/equal-steps/self-combined-1/model.pt"
    python -m scripts.wm_experiments.closed_loop commands "$WM_STUDY/equal-steps/self-combined-1/model.pt" --name colab-combined1 --s4a-policy /ABSOLUTE/PATH/TO/step-010000.pt --gpus 0 --workers 10

The direct equivalent, for manual execution only after you choose to evaluate:

    python -m assignment.training.planning.evaluate /ABSOLUTE/PATH/TO/step-010000.pt \
      --kind goal --world-model "$WM_STUDY/equal-steps/self-combined-1/model.pt" \
      --goals dataset/goals/scripted-val300-every80/goals.npz \
      --split val --start-seed 100000 --scenes 300 --target-count 4 --horizon 1795 \
      --sample-seeds 0 2 3 --gpus 0 --workers 10 \
      --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.5}' \
      --out-dir runs/wm-closed-loop/colab-combined1/s4a_goal16

Use a new output directory. This is unchanged s4a + original GoalPlanningAgent. Deterministic
models can use closed_loop export INPUT OUTPUT for the original loader; diffusion variants
require this branch's jepa.py.

Full diffusion uses 10 predictor calls per rollout step by default. Training fit does not
establish compliance with the **3× agent-computation limit**. Measure mean agent_s relative to
the official released-world-model planner on identical GPU/count/workers/protocol before
adopting it. Tune denoising steps on select only, never after seeing reserved test results.

## Decisions, untested assumptions and blockers

Reuse the trainer, objectives, suites, evaluator and visualizer. The small separate launcher is
foreground/sequential; it does not invoke the existing large-GPU concurrency launcher.
Add opt-in durable checkpoints, mmap data, evaluation chunk size and explicit evaluation FP32.
CPU/GPU/auto defaults remain available outside this notebook.

All new tests are supplied but **not executed**. Run them manually later if desired:

    python -m unittest discover -s tests -p 'test_colab_world_model.py'

Potential blockers: free T4 capacity, Colab package changes, private token scope/SSO, HF API/LFS
metadata availability, changed release hashes, disk for expanded caches, Drive quota/sync,
actual peak RAM/VRAM and cross-version CUDA RNG compatibility. The workflow stops instead of
paying for compute, weakening verification, changing scientific settings or launching another
batch. Batch 64/FP32/mmap are conservative choices, not measured performance claims.
