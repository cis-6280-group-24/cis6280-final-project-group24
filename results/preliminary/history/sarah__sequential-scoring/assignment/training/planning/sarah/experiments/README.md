# Stacking diagnostic framework

Use this package to investigate candidate availability, world-model predictions,
candidate scoring, and physical task outcomes. The baseline planner and training
code are outside this package and are unchanged.

**Start with the saved-data workflow below.** It needs no GPU, checkpoints,
simulator rendering, or new experiments. All commands run from the repository root.

## Setup

Use an existing project environment when available:

```bash
source .venv/bin/activate
EXP=assignment.training.planning.sarah.experiments
BASE=assignment/training/planning/sarah/experiments
python -m "$EXP" --help
```

For a new environment, Python >=3.10 is declared in pyproject.toml:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

This installs the repository's declared dependencies. CPU execution is sufficient
for the offline commands. The archived runs used Python 3.12, an RTX 5090 and the
package versions recorded in each manifest. Exact simulation replay additionally
requires compatible physics/rendering versions and assets; see
[simulation and inference](docs/running_simulations.md).

## Get the saved states and trajectories

Obtain **cis6280-diagnostics-v1.zip** from the PR author through the team's shared
file location. It is a 22,315,420-byte data-only bundle; it is deliberately not
committed to Git. The verified hash and inventory are in
[artifact distribution](docs/artifacts.md).

Import to a **new directory**; the importer refuses to overwrite an existing one:

```bash
python -m "$EXP" artifacts import \
  --archive ~/Downloads/cis6280-diagnostics-v1.zip \
  --sha256 65e2b5a6def4bcb01afad7e2eae245742e654f3fb7711e2773909e873181f840 \
  --dest "$BASE/results/shared-v1"
DATA="$BASE/results/shared-v1"
```

The bundle contains the pilot states, full candidate trajectories, later studies,
recovered intermediate predictions, original reports, and manifests. Checkpoints
are unnecessary for the following commands.

## Reproduce the offline diagnostics

Choose fresh output directories. These commands read existing artifacts and do
not sample actions, load model weights, or step a simulator.

```bash
# Five-alpha scoring comparison, including the known 24-second regret.
python -m "$EXP" trajectory-scoring --results-root "$DATA" \
  --out "$BASE/results/my-reports/trajectory-scoring"

# Candidate 5 against candidates retaining two boxes.
python -m "$EXP" failure-timeline --results-root "$DATA" \
  --out "$BASE/results/my-reports/failure-timeline"

# Early-state versus release-state window comparison.
python -m "$EXP" timing-report --source "$DATA/state_timing" \
  --early "$DATA/extended_pilot/sensitivity" \
  --out "$BASE/results/my-reports/state-timing"

# Report the already-completed policy/planner continuation comparison.
python -m "$EXP" paired-report --source "$DATA/paired_continuation" \
  --out "$BASE/results/my-reports/paired-continuation"
```

Offline rescoring and failure analysis were verified against a fresh import of the
bundle: selections, task outcomes, regrets and failure events matched the archived
results. CPU reductions can differ slightly from the original GPU reductions;
the code checks terminal-score tolerances and baseline selection before proceeding.

## Choose the right diagnostic

| Question | Command | Work performed |
|---|---|---|
| Does the world model predict/rank saved policy candidates accurately? | prediction-quality | Collection/simulation, or report-only mode |
| Does a longer task window distinguish candidates? | window-sensitivity | Simulation; --report-only avoids simulation |
| Do later release-phase states help? | state-timing | scan/collect simulate; audit runs inference |
| What did the state-timing comparison find? | timing-report | Offline |
| Does terminal/mean trajectory scoring select better existing candidates? | trajectory-scoring | Offline by default |
| When did candidate 5 lose counted membership? | failure-timeline | Offline |
| Does the existing planner change continuation behavior? | paired-continuation | Simulation and planner inference |
| What happened in the saved paired comparison? | paired-report | Offline |
| How do I transfer or verify saved data? | artifacts | File operations only |

Use `COMMAND --help` for arguments. `--recover-predictions` on trajectory-scoring
is an explicit inference opt-in; it is unnecessary with bundle v1.

The case-study commands currently reproduce the documented fixed four/eight-state
profiles, and failure/paired studies target s100038-r0-t00630-timing, candidate 5.
They are not generic benchmark launchers. Core APIs support external candidate
sets; see [methodology and extension](docs/methodology.md).

## Code map

```text
experiments/
  __main__.py             unified, lazy-loading command dispatcher
  artifacts.py            checksummed data transfer
  core/                   artifacts, inference, replay, continuation, metrics,
                          collection/evaluation workers and common reporting
  studies/                individual research workflows and offline reports
  tests/                  unit and optional simulator integration checks
  docs/                   methodology, reproduction, results and migration
  results/                generated results (ignored)
  bundles/                distributable data archives (ignored)
```

Root-level Python modules and the old analysis packages are compatibility shims.
Edit implementations in core/ and studies/, not the shims.
[Migration details](docs/migration.md) explain old commands and historical records.

## Tests

```bash
python -m unittest "$EXP.tests" -v
```

This includes tiny-model unit tests, not pretrained inference or scientific runs.
The MuJoCo integration test is skipped by default. To deliberately run it in a
compatible EGL environment:

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl RUN_SIM_TESTS=1 \
  python -m unittest "$EXP.tests" -v
```

Organization validation: 27 tests, 26 passed and one simulator test intentionally
skipped. Bundle tests cover corruption, unsafe paths and refusing overwrite.
Historical scientific results are summarized in [completed results](docs/completed_results.md).

## Sequential multi-subgoal planner experiment

- [Scoring equations, edge cases and reproduction](docs/SEQUENTIAL.md)
- [Five-scene paired results and interpretation](docs/SEQUENTIAL_RESULTS.md)
- Runner: `studies/sequential_benchmark.py`; generated artifacts: `results/sequential_subgoals_v1/` (ignored).
- Focused tests: `tests/test_sequential_planning.py`, included in the experiments test suite.

The planner class remains in the shared `assignment/training/planning/sequential.py`
module, with minimal integration in `agent.py` and `evaluate.py` for `--kind sequential`.
Run all experiment unit tests without launching a benchmark:

```bash
python -m unittest assignment.training.planning.sarah.experiments.tests
```
