# Explicit inference or simulation

These commands are for deliberately generating new results, not for reproducing
the bundled offline analyses. They were not rerun during the organization pass.

Use the repository's existing setup instructions and scripts/setup.sh for the
physics assets and locked project environment. That setup script installs dependencies,
downloads hand assets and creates a simulator during its final check. It is not
needed just to read CSVs/plots or run the saved-array analyses.

On WSL/Linux with NVIDIA/EGL:

```bash
source .venv/bin/activate
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
EXP=assignment.training.planning.sarah.experiments
BASE=assignment/training/planning/sarah/experiments
POLICY=checkpoints/policy/df-smwm-c1-sigma04/policy.pt
MODEL=checkpoints/jepa/smwm-c3/model.pt
GOALS=dataset/goals/scripted-val300-every80/goals.npz
```

Get pretrained files using the release instructions in assignment/training/README.md.
The bundle does not redistribute checkpoint weights. Archived manifests identify
their expected hashes. Explicitly supply the world-model path: the policy's embedded
original path may not exist on another machine. Runtime lookup can remap archived
checkpoints/ and dataset/ suffixes to this checkout, without changing saved metadata.

Minimal pretrained correctness smoke (simulation and inference):

```bash
python -m "$EXP" prediction-quality run --smoke \
  --policy "$POLICY" --world-model "$MODEL" --goals "$GOALS" \
  --out "$BASE/results/new-pretrained-smoke"
```

Nested task-window evaluation of the historical four early states:

```bash
python -m "$EXP" window-sensitivity --source "$BASE/results/shared-v1/pilot" \
  --windows 8 16 24 --workers 1 --out "$BASE/results/new-window-run"
```

The state-timing profile has scan, collect and audit phases; use
`python -m "$EXP" state-timing --help`. Collection requires its prior selection.json.
Its four source IDs and event-selection criteria are documented in STATE_TIMING.md.

Explicitly recover missing predictions (four world-model batches, no simulation):

```bash
python -m "$EXP" trajectory-scoring --results-root "$BASE/results/shared-v1" \
  --recover-predictions --out "$BASE/results/new-recovered-scoring"
```

The fixed candidate-5 paired continuation:

```bash
python -m "$EXP" paired-continuation --results-root "$BASE/results/shared-v1" \
  --out "$BASE/results/new-pair"
python -m "$EXP" paired-report --source "$BASE/results/new-pair" \
  --out "$BASE/results/new-pair-report"
```

Exact replay can fail on a different simulator/renderer/package stack. Stop on
validation failure; do not relax checks or substitute approximate states.
Historical CPU/physics source hashes are preserved. Original prediction-quality
evaluate mode requires its original provenance; use a new collection after code
changes rather than overwriting archived results.

Measured historical runtimes on RTX 5090: pilot ~55m; four-state nested evaluation
~9-10m; targeted state collection ~3.5m; paired continuation ~34s. These are
measurements, not runtime guarantees.
