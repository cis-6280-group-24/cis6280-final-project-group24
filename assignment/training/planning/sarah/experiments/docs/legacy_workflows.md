# Frozen-model stacking diagnostics

All implementation and default outputs live in this directory. The existing
`GoalPlanningAgent`, evaluation scripts, pretrained models, and Colab notebook are unchanged.
No training or alternative deployed planner is implemented.

## What this measures

For each saved baseline decision, the framework uses the **same policy candidates**
for the baseline world-model prediction and independent simulator rollouts.

- **Goal oracle:** minimizes squared latent distance between the actual final image
  encoding and the active subgoal. This tests prediction/ranking under the baseline objective.
- **Task oracle:** maximizes the **final instantaneous connected-tower count**.
  Peak count, count loss, tower height, and retention of initial tower members are
  also recorded. They are not silently combined into a new score.
- **Prediction accuracy:** compares predicted and observed unnormalized encoder
  latents after each complete five-action block, grouped by initial current count.
- **Candidate availability:** counts candidates improving final tower count over
  the initial count.

Oracles evaluate full open-loop chunks. The deployed baseline executes only the
first block and replans. These measurements diagnose a candidate set, not the
success rate of an oracle-controlled episode.

## Existing local environment

Run from the repository root in WSL/Linux, using the existing virtual environment:

```bash
source .venv/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
EXP=assignment.training.planning.sarah.experiments
BASE=assignment/training/planning/sarah/experiments
```

Dependencies are already listed in the project's `pyproject.toml`: NumPy,
PyTorch, MuJoCo, and Matplotlib. Tests use Python's `unittest`; pytest is not required.
No new environment is needed.

Use the released artifacts described in `assignment/training/README.md`:

```bash
# Only needed if these artifacts are not already on your machine.
hf download YongYong/cis6280-stack-world-models-v2 \
  jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  goals/scripted-val300-every80/goals.npz --local-dir dataset

POLICY=checkpoints/policy/df-smwm-c1-sigma04/policy.pt
MODEL=checkpoints/jepa/smwm-c3/model.pt
GOALS=dataset/goals/scripted-val300-every80/goals.npz
```

The released dataset's `onpolicy-smwm-c3` shards already contain counterfactual
latent targets, but lack current tower counts and complete replay information.
They are not silently treated as valid stack-height diagnostic states.

## First run on the RTX 5090

Start with one scene, two candidates, two future blocks, and 30 control steps:

```bash
python -m "$EXP" run --smoke \
  --policy "$POLICY" --world-model "$MODEL" --goals "$GOALS" \
  --out "$BASE/results/pretrained-smoke"
```

Smoke mode requests one height-0 state with full model context, repeats all
candidates in reverse order, and compares exact simulator outcomes. If no state
qualifies, it reports that explicitly. This is a correctness check, not a
stack-height experiment.

Then a small diagnostic pilot at the **baseline 16-block horizon**:

```bash
python -m "$EXP" run \
  --policy "$POLICY" --world-model "$MODEL" --goals "$GOALS" \
  --scenes 5 --sample-seeds 0 2 --candidates 16 --horizon-blocks 16 \
  --episode-steps 1795 --per-height 1 --interval-blocks 16 \
  --workers 1 --gpus 0 --out "$BASE/results/pilot"
```

This uses ten baseline episodes, not the full 300-scene benchmark. Start with one
worker to measure local memory and runtime. `--workers 2` uses separate spawned
processes, each with its own MuJoCo renderer and model. Each worker keeps candidate
simulation sequential; it batches candidate world-model prediction and encodes
one simulated future frame at a time. `--gpus 0,1` assigns workers round-robin.
A shared 96 GB GPU does not require a different algorithm; increase workers only
after measuring throughput and respecting the shared machine's allocation.
No automatic GPU-memory-based scaling or model downloads occur.

## Separate collection, reuse, and targeted taller states

```bash
python -m "$EXP" collect \
  --policy "$POLICY" --world-model "$MODEL" --goals "$GOALS" \
  --scenes 5 --sample-seeds 0 2 --candidates 16 --horizon-blocks 16 \
  --per-height 1 --out "$BASE/results/collected"

python -m "$EXP" evaluate --out "$BASE/results/collected" --workers 1 --verify-replay
python -m "$EXP" report --out "$BASE/results/collected"
```

Repeat collection with the same output/configuration to skip completed episodes.
Increasing `--scenes`, changing `--scene-seeds`, or adding `--sample-seeds`
extends the collection. Completed evaluations are reused. Incomplete episodes
restart deterministically from their scene seed. Evaluation replays saved raw
actions without re-running policy inference for the prefix.

Use `--scene-seeds 100038 ... --heights 3 --per-height 2` in a **new output directory**
to focus on known promising scenes. Only scene IDs present in the subgoal archive
are accepted. The collector continues until quotas are met or the episode ends;
it never manufactures a tower. Missing categories stay missing.

Collection chooses the first qualifying full-context states, spacing samples
within each height by `--interval-blocks`, with a quota **per scene and policy seed**.
This is reproducible but not uniform sampling over episode time. Record this
selection bias when interpreting taller survivor states.

Configuration, source/asset hashes, package versions, and checkpoint/goal hashes
are recorded in `manifest.json`. Changed scientific configuration or provenance
requires a new output directory. Keep the source checkout and environment when
reusing rare states. Evaluation uses the collection's checkpoint paths, candidate
count, horizon, and planner settings; it does not regenerate candidates.
Only scheduling/verification options apply during evaluation.
`--device cpu` is supported for inference, but rendering still uses EGL; use the
same device for collection and evaluation.

## Replay and baseline fidelity

The baseline's existing `step` method performs collection decisions. A temporary
instance wrapper observes its policy sample without changing the returned tensor.
The observer is removed immediately. Saved inputs include:

- all executed raw prefix actions and the exact MuJoCo integration-state vector;
- the current RGB frame and relevant recent RGB observations;
- current and previous unnormalized encoder latents;
- normalized previously executed action blocks and padded policy context;
- the sampler's generator state immediately before the baseline call;
- normalized proposals, clipped raw candidate actions, active goal, and baseline scores.

The proposed chunks remain float32. The world model consumes the original,
unclipped normalized proposals, exactly as the baseline does; the simulator receives
clipped and denormalized raw actions. Previously executed blocks use the baseline's
re-normalized clipped values. No float16 storage conversion is introduced. Predicted goal scores use the same
PyTorch float32 reduction on the inference device as the baseline, preserving its
argmin behavior even when NumPy reduction rounding could break a near tie.

Persisted states use an **exact action-prefix replay mechanism**, not an approximate
qpos reset. A fresh environment replays each saved action and must match both the
full integration-state vector and the initial camera frame bit-for-bit. A mismatch
fails the evaluation and is recorded. Exact replay across changed hardware,
MuJoCo versions, or renderers is not promised.

Within a candidate evaluation, `Snapshot` copies all `MjData` and all Python fields
mutated by ordinary simulator stepping, including the entire bounded history deque.
It restores those copies between candidates and in a `finally` block. It does not
call `mj_forward` after restoration, which could perturb warm starts or derived
state. Each process owns its environment; no renderer is shared across processes.

The oracle steps the underlying simulator, not the task wrapper, to complete the
same horizon even if the task would announce early success. States without enough
simulator time for the full horizon are excluded during collection. No candidate
is silently shortened. Native simulator errors invalidate the whole state's
comparison and are logged in `failures/`.

## Physical metric interpretation

`assignment.training.data.signals.tower` finds the largest connected supported
structure in the goal zone, excluding hand-contact and ground-contact objects.
Separate side-by-side boxes are not summed into a tower. This is an instantaneous
progress metric, not the simulator's hands-off terminal verification score.

The task wrapper sets `placed = count - start_count`; its evaluator separately
tracks the maximum over the episode. This implementation labels states with the
**current** `tower(...).members.sum()`, never an earlier maximum.

`count_loss` means any count below the starting count during the chunk. It is a
loss-of-count proxy, not a proven physical collapse: intentional unstacking or a
brief hand contact can trigger it. Member-retention counts track how many initial
largest-tower objects remain in the current largest tower, and can change if the
largest connected component changes. Heights use the existing tower function's
upper object bounds in meters. No new contact/stability physics is invented.

Task-oracle ties are often extensive. Agreement accepts every numerical optimum;
canonical indices use first argmin/argmax only for audit. Inspect the full tie sets,
oracle-set overlap, and physical traces before claiming objective misalignment.
All comparisons have a fixed horizon within one collection. Do not pool different
horizons or candidate counts.

## Outputs and interpretation

See [SCHEMA.md](SCHEMA.md) for explicit shapes, units, and field definitions.
Outputs include per-state and per-candidate CSVs, JSON summaries, raw NumPy audit
archives, a Markdown report, and six PNG figures:

1. Final latent error versus initial current tower count.
2. Latent error versus future block, with a curve per initial count.
3. Tie-aware goal/task oracle agreement versus initial count.
4. Goal/task oracle regret versus initial count.
5. Fraction of improving candidates versus initial count.
6. Predicted versus actual candidate ranks for a median-error state per height.

Scene-level summaries average states and policy seeds within a scene, then weight
scenes equally. Bootstrap intervals resample scenes, retaining within-scene
dependence. Single-scene intervals are undefined. Missing rank correlations are
excluded with their valid-scene count recorded. Per-step curves and boxplots are
descriptive; intervals are provided for scalar summaries in JSON/report.

- **H1:** increasing MSE and worse goal ranking support prediction failure.
- **H2:** fewer improving candidates and poor best-available task outcomes support
  candidate scarcity.
- **H3:** accurate goal ranking but poor task outcomes and disjoint oracle optima
  support goal-objective misalignment.

Counterevidence and limitations are described in the generated report. These
hypotheses can coexist; the experiment does not establish primary causation.
Scene difficulty, subgoal, and episode time can confound stack height. Stable
supported states at taller heights are a selected subset of successful scenes.
Compare within scenes where possible and report missing categories honestly.

## Tests and software-only smoke fixtures

```bash
python -m unittest "$EXP.tests" -v
RUN_SIM_TESTS=1 python -m unittest "$EXP.tests" -v
```

The first command skips EGL/simulator integration; the second exercises it.
Tests cover exact observation/history restoration, repeated and permuted candidate
rollouts, normalization, seeded sampling, temporal alignment, current-count labels,
nonnegative regret, known rankings and ties, scene weighting, and observation of
the baseline without changing its behavior or source.

If pretrained artifacts are unavailable, tiny **random, untrained** versions of
the real model classes can exercise the pipeline:

```bash
python -m "$EXP.smoke_fixture"
FIX="$BASE/results/random-fixture"
python -m "$EXP" run --smoke \
  --policy "$FIX/random-policy.pt" --world-model "$FIX/random-world-model.pt" \
  --goals "$FIX/goals.npz" --out "$BASE/results/software-smoke"
```

To additionally check two-worker rendering isolation, use a fresh directory:

```bash
python -m "$EXP" run \
  --policy "$FIX/random-policy.pt" --world-model "$FIX/random-world-model.pt" \
  --goals "$FIX/goals.npz" --scenes 1 --sample-seeds 0 1 \
  --candidates 2 --horizon-blocks 2 --episode-steps 30 --heights 0 \
  --per-height 1 --interval-blocks 1 --workers 2 --verify-replay \
  --out "$BASE/results/software-workers"
```

Fixture reports and plots are labeled **software test only**. They are not evidence
for H1, H2, or H3. No training is performed. The local `.gitignore` excludes default
results, NumPy archives, and checkpoints. If you choose an output outside this
folder, ensure it is ignored before committing. No videos or notebooks are generated.

## Extended task-window sensitivity

See [EXTENDED.md](EXTENDED.md) for the reusable continuation evaluator, commands,
validation and completed 8/16/24-second sensitivity results. No tested window met
the 50% discrimination criterion; no further evaluation was automatically launched.

## Final state-timing diagnostic

See [STATE_TIMING.md](STATE_TIMING.md) for the executed four-state release-phase
comparison, exact commands, validation and limitations. Its practical task-evaluation
window is 16 seconds; model prediction remains fixed at eight seconds.
