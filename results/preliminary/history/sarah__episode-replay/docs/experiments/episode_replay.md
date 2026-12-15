# Episode replay with a spectator camera

`assignment/training/planning/replay.py` re-runs evaluated episodes and records them from a fixed
third-person camera, so successful and failed stacking attempts can be inspected visually.

## How a replay is reproduced

A replay calls the same `evaluate.run_episode` used by `planning.evaluate` and
`scripts.run_s4a_planners`. Everything it needs comes from the report:

| Field | Source (first found) |
|---|---|
| agent kind, policy, world model, agent config | report |
| sample seed, task (target count, horizon, termination) | report, then `manifest.json` |
| goal file | report `goals`, then the `*goals.npz` entry in `manifest.json` `files` |
| observation resolution | report, then `manifest.json`, then 128 |

The episode seed is `scene_seed + 1e6 * sample_seed`, as in evaluation. Replays run in one process,
with one torch thread and EGL, matching the evaluation workers.

**Fidelity.** The physics and the policy sampler are seeded, but GPU kernels are not bit-deterministic.
A replay can therefore drift from the original run. Each replay compares `success`, `steps`,
`max_placed`, `final_count` and `ground_falls` with the report entry. It prints `[reproduced]` or
`DIVERGED {...}` and stores the result in the JSON sidecar (`reproduced`, `divergence`). Treat a
diverged video as a sample of the same policy on the same scene, not as the recorded episode. The
filename and sidecar describe the replayed outcome, not the reported one. Truncating with `--horizon`
disables the check.

## The spectator camera is not an observation

`run_episode` takes an optional observer. It is called after the policy has acted and after each
physics step, and it may only read the simulator. The spectator:

- copies the model (`copy.deepcopy`) and keeps its own `MjData`;
- copies the physics state into that mirror with `mj_getState`/`mj_setState` and runs `mj_forward` on
  the mirror only;
- renders with its own `mujoco.Renderer` and a free camera.

The env's model, data, and front/side wrist cameras are never touched. `tests/test_replay.py` checks
this: a fake agent records a hash of every observation it receives. Runs with and without the
spectator give identical observation sequences and identical results.

Default framing: azimuth 125°, elevation −26°, distance 1.0 m, look-at (0.03, 0, 0.15). This keeps a
fully raised hand, all four boxes, the tower and the goal pad in view. Override it with
`--azimuth --elevation --distance --lookat`.

## Video contents

- Spectator view, 1280×720 by default (`--width --height`).
- Overlay with the method, scene seed, step, simulated time, current stack count, max stack count and
  ground-fall count. A red **GROUND FALL** banner shows for 1.5 s of simulated time after each new
  fall. Falls are also listed in the sidecar `events`.
- `--wrist` appends the exact 128 px front and side images the policy received (refreshed every 5
  control steps, upscaled with nearest-neighbour). Goal-conditioned planners also get a second column
  with the current subgoal.
- `--speed`: 1 is real time (10 control steps per second, encoded at 30 fps). 0.25 is 4× slow motion
  (frames repeat). 4 is 4× faster (frames drop).

## Commands

Run from the repository root with the project venv. Every command except `list` runs the policy, so
it needs the GPU and the checkpoint files named in the report.

```bash
PY=/home/sarah/projects/cis6280-final-project/.venv/bin/python
R=presentation_evidence/s4a-planners-full-w8

# Inspect selections (no simulation)
$PY -m assignment.training.planning.replay list $R/goal16.json --preset fastest-success
$PY -m assignment.training.planning.replay list $R/goal16.json --failure --ground-falls any --min-placed 2

# Presets: fastest-success, slow-success, four-then-failed, three-boxes
$PY -m assignment.training.planning.replay record $R/goal16.json --preset four-then-failed --limit 3 --wrist
$PY -m assignment.training.planning.replay record $R/policy_only.json --seeds 100035 --speed 0.25

# Same scenes and seed, side by side (2-4 panels; overall width is split between panels)
$PY -m assignment.training.planning.replay compare $R/policy_only.json $R/goal16.json --seeds 100035 100038
$PY -m assignment.training.planning.replay compare $R/goal16.json --seeds 100035 \
    --world-models checkpoints/jepa/smwm-c3/model.pt runs/wm/teacher/model.pt

# Interactive viewer (needs a display, e.g. WSLg; uses GLFW instead of EGL)
$PY -m assignment.training.planning.replay view $R/goal16.json --seed 100035 --speed 0.5
```

Filters: `--success/--failure`, `--min-placed/--max-placed/--exact-placed`, `--ground-falls any|none`,
`--min-steps/--max-steps`, `--seeds`, `--limit`. They combine with a preset. Requested `--seeds` that
are missing from the report are still replayed, without an outcome check.

## Output

By default, files go to `<report dir>/replays/<preset or selected>/`, or `.../replays/compare/` for
`compare`. Names describe the replayed episode:

```
goal16.s100035.sample0.success.max4-steps812-falls0.mp4   # + .json sidecar
s100035.sample0.policy_only-fail-max2vsgoal16-success-max4.mp4
```

Existing files are never overwritten: a `-2`, `-3`, … suffix is added. Sidecars record the report,
resolved configuration, goal file, camera, speed, report and replay code versions, the replay result,
the report entry, the reproduction check and the fall events.

## Status

The interactive viewer has not been exercised: it needs a display, and no real episode has been
replayed yet. The camera, overlay and wrist panel were checked on fake-agent renders.
