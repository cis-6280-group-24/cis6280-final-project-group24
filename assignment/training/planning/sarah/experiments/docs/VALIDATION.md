# Validation record

This first section records the initial software-only checks. Subsequent pretrained
validation and the extended sensitivity run are summarized at the end.

Validated on 2026-11-11 in the existing WSL virtual environment, using an NVIDIA
GeForce RTX 5090. No environment installation or training was performed.

## Passed checks

- 14 unittest tests, including real MuJoCo/EGL integration: all passed.
- Full-context baseline observer matches unobserved baseline actions and scores.
- Fixed generator state reproduces the same candidate samples.
- Full MjData and bounded history restore exactly after more than 31 control steps.
- Repeated candidates and reversed candidate evaluation order produce identical outcomes.
- Temporal alignment, normalization, current tower labeling, known rankings,
  numerical ties, nonnegative regrets, and scene weighting are covered.
- Exceptions restore the simulator; failed verification excludes stale results.
- One-worker CUDA CLI smoke: one state collected and evaluated, zero failures.
- Two-worker CUDA/EGL smoke: two states collected and evaluated, zero failures.
- Both smoke runs verified exact persisted action-prefix replay, initial RGB equality,
  and reversed candidate order. Each generated six plots, CSVs, JSON and a Markdown report.
- Git whitespace checks passed. All new trackable files are in this folder;
  generated checkpoints, archives, plots and reports are ignored.

## Reproduction commands

Run from the repository root, with the existing environment active:

```bash
EXP=assignment.training.planning.sarah.experiments
BASE=assignment/training/planning/sarah/experiments
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
RUN_SIM_TESTS=1 python -m unittest "$EXP.tests" -v
python -m "$EXP.smoke_fixture"
FIX="$BASE/results/random-fixture"
python -m "$EXP" run --smoke \
  --policy "$FIX/random-policy.pt" --world-model "$FIX/random-world-model.pt" \
  --goals "$FIX/goals.npz" --out "$BASE/results/validated-smoke"
python -m "$EXP" run --scenes 1 --sample-seeds 0 1 \
  --candidates 2 --horizon-blocks 2 --episode-steps 30 --heights 0 \
  --per-height 1 --interval-blocks 1 --verify-replay --workers 2 \
  --policy "$FIX/random-policy.pt" --world-model "$FIX/random-world-model.pt" \
  --goals "$FIX/goals.npz" --out "$BASE/results/validated-workers"
python -m "$EXP" evaluate --out "$BASE/results/validated-workers" \
  --workers 2 --verify-replay
```

Skip fixture generation when resuming an existing run: checkpoint identities are
content-hashed and are intended to remain immutable. Use a new output directory
if code, package versions, assets or checkpoint contents change.

## Scope of validation

The smoke tests use tiny RANDOM, UNTRAINED instances of the repository's real
model classes and the actual simulator. They validate the implementation, not
world-model prediction quality or any research hypothesis. Only height-0 states
were collected in these short software tests.

Released pretrained checkpoints and goal archives were not present in this
repository. Their compatibility, longer contact-rich rollouts, and height-1/2/3
collection remain to be verified with the pretrained smoke and pilot commands
in README.md. No 300-scene benchmark was run.

The task oracle uses final instantaneous connected-tower count. It does not
measure hands-off terminal stability. Exact replay is required and can reject
states after hardware, renderer, source or package changes.

## Baseline preservation

The baseline files had existing working-tree modifications before this work.
Their before/after SHA256 hashes are identical:

- agent.py: 216733b83b6384439804dcdbebfc4242eab437205ca481444fe996e805fad843
- evaluate.py: c91d4427c8f434334a57287da9d963ed74e179d272691d6fcdb0b99021197d8f

No commits, pushes, merges, branch changes, notebook edits or baseline edits were made.

## Subsequent pretrained and extended validation

The released checkpoints and goals were subsequently downloaded and verified.
The pretrained smoke and five-scene pilot completed successfully; their generated
records are under results/pretrained-smoke and results/pilot.
The extended continuation smoke and four-state sensitivity run also passed, with
no failures and exact reproduction of the original eight-second pilot traces.
See [EXTENDED.md](EXTENDED.md) for results, stopping decision, runtime and commands.
The original 14 tests plus eight extension tests passed (21 together, followed by
the additional prefix-history test). The optional timing collector has not had a
pretrained end-to-end run.

This follow-up is on sarah/extended-task-diagnostics, based on the previous
experiment branch. The main PR template was copied into its working tree. Existing
main and sarah/world-model-diagnostics refs are unchanged, and both baseline
file hashes above remain identical. No commits, pushes or generated artifacts
were added to a commit. Existing unrelated working-tree edits were preserved.

## Final state-timing validation (2026-11-13)

24 tests passed, including simulator integration and the two transition-selector
tests. Four source endpoints and four newly collected states replay exactly.
An independent pretrained audit reproduced policy samples, real observation
encodings, action history, normalization and world-model scores bit-for-bit.
The two-candidate continuation smoke passed in reversed order; its overlapping
trajectory also exactly matches the full run. Four states / 64 candidates then
completed 8/16/24-second evaluation without failures. See [STATE_TIMING.md](STATE_TIMING.md).
The baseline agent/evaluator hashes remain unchanged. No commits or pushes.
