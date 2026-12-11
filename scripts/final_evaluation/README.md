# Final evaluation (official Stage 5 protocol)

This directory runs the **unmodified official evaluator** (`python -m assignment.training.planning.evaluate`) and turns its JSON reports into report tables. It never scores episodes itself. Every run uses the Stage 5 arguments from `assignment/training/README.md`:

```
--scenes 300 --sample-seeds 0 2 3 --target-count 4 --horizon 1795
```

The evaluator defaults `--split val --start-seed 100000 --resolution 128` are kept: 300 validation scenes (100035…103240) × 3 sample seeds = **900 episodes per configuration**.

| File | Purpose |
|---|---|
| `configs.py` | Protocol constants, artifact paths and hashes, verified-equivalent evaluator commits, the configuration registry |
| `launch.py` | `list`, `hardware`, `run [--dry-run] [--sample-seeds …]`, `import-report` |
| `hardware.py` | CPU, RAM and GPU detection and worker-count recommendation |
| `reports.py` | Reads and validates the evaluator's JSON; reads timing and checkpoint provenance |
| `aggregate.py` | CSV and Markdown results, compute ratio vs the official baseline planner, points, paired comparisons |
| `bench_workers.py` | Optional short throughput and memory probe for choosing `--workers` |
| `../../tests/test_final_evaluation.py` | Unit tests on synthetic reports (no simulator or GPU) |

**Branch.** Run everything from `sarah/final-evaluation` (worktree `.worktrees/final-eval`). It is `sarah/s4a-planner-comparison` (`044c227` = `main` `8c17e0c` + extra planner kinds) plus this directory. For `--kind df` and `--kind goal`, its evaluator and agents behave identically to `main`. `GoalPlanningAgent` now calls `select_candidate()`, which by default returns the same `argmin`.

---

## 1. Configurations

| Label | Name | Priority | `--kind` | Policy | `--configs` |
|---|---|---|---|---|---|
| **A** | `official_planner` | required | `goal` | official c1 | `{"candidates":16,"generate":16,"execute":1,"tau":0.25}` |
| **B** | `s4a_policy` | required | `df` | s4a | `{"generate":16,"execute":1,"noise_scale":0.5}` (PR #7's exact config) |
| **C** | `s4a_goal16` | required | `goal` | s4a | `{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.5}` |
| D | `s4a_elite32` | optional | `elite` | s4a | C + `"elites":4,"per_elite":4,"sigma":0.3,"control_extra":0` |
| D2 | `s4a_sequential16` | optional | `sequential` | s4a | same as C |
| D3 | `s4a_noise_mppi` | optional | `mppi_noise` | s4a | C + `"samples":16,"iters":1,"sigma":0.5,"sigma_decay":0.5,"lam":0.1,"select":"min"` |
| R | `official_policy` | optional | `df` | official c1 | `{"generate":16,"execute":1}` |

Roles:
- **A** is the official baseline planner. It is the only denominator of the compute ratio.
- **B** is Jilu's best trained policy without world-model ranking (Experiment A, "without"). It is also the best verified configuration (E): 2.73, but on seed 0 only.
- **C** is B plus the original world-model ranking (Experiment A, "with"). It is the proposed final configuration.
- D, D2 and D3 are optional planner experiments; R is optional.

`--config required` runs **A, B and C** only. Optional experiments run only when named; there is no `all`.

B and C differ only by world-model ranking (`candidates`, `tau`, `--kind goal`, goals). The policy, `noise_scale`, `n_steps` = 10, `lag` = 0, `generate` and `execute` are the same.

### Evidence for the selection

| Comparison (matched) | Policy | n | Result |
|---|---|---|---|
| goal16 vs policy-only | s4a | 32 scenes × seed 0 | **+0.625 [+0.06, +1.19]**, 16/6/10: the only planner gain with a CI above 0 |
| noise MPPI / sequential / elite / best-of-32 / action MPPI vs goal16 | s4a | same 32 | −0.03 / −0.16 / −0.22 / −0.34 / −2.06: none beats the original planner |
| elite vs best-of-16 | c1 | held-out 16 × seed 0 | +0.31 [−0.25, +0.94]: the only positive matched estimate for a modification; not replicated on s4a |
| action MPPI vs best-of-16 | c1 | 16 × 3 seeds | −0.48 [−0.81, −0.15] |
| best-of-32 vs best-of-16 | c1 | 16 × 3 seeds | −0.17 [−0.60, +0.31] |

Sources: `presentation_evidence/s4a-planners-full-w8/comparison.md`, `mppi_report.md` on `origin/jilu/planner-tuning`, and Sarah's candidate-budget and noise-refinement reports. All modification evidence is from small, single-seed screens, and gains are **not additive**: on s4a, every modification adds less than the original planner does.

The screen's agent-time ratios (elite 2.7×, noise MPPI 4.7×) are **relative to s4a goal16, not to the official planner**. They say nothing about compliance with the 3× limit; only A, measured on the same GPU, can establish that.

---

## 2. s4a discrepancy: 1.969 locally vs 2.73 (PR #7)

The screen's s4a policy-only result on the first 32 B300 scenes (seed 0) is **1.969**. PR #7 reports **2.73** on all 300 scenes (seed 0).

| | Local screen (32) | PR #7 (300) |
|---|---|---|
| Four boxes reached | 12.5% | 39.7% |
| Final success | 3.1% | 32.7% |
| Zero-box episodes | 6/32 | ≈ 6% |
| Ground-fall episodes | 7/32 | — |

**Checked statically:**

| Item | Finding |
|---|---|
| Policy checkpoint | `assignment/training/shared_data/step-010000.pt`, SHA256 `97ee842d…b338`, identical to the Google Drive copy (`Downloads/shared_data-…-1-002`). Its embedded `info.args`: `out=runs/policy/stage4/s4a`, `init=runs/policy/stage3/c3a/step-030000.pt`, `success_only=True`, 10,000 steps, seed 0; `train_episodes = train_success_episodes = 3652`. Config: `context=3`, `obs_logit_bias=-log 3`. **This is s4a 10k**, not c3a, s4a20 or s4b. Whether Jilu evaluated a byte-identical file is unconfirmed: ask for her `sha256sum`. |
| World model | `checkpoints/jepa/smwm-c3/model.pt` = HF LFS SHA256 `26590118…21aa`. Jilu's command uses the same path from the same HF repo. The policy's `z_mean`/`action_mean` match the official c1 checkpoint exactly, so both are normalized for this encoder. |
| Inference settings | Screen: `{"generate":16,"execute":1,"noise_scale":0.5,"n_steps":10,"lag":0}`; PR #7: `{"generate":16,"execute":1,"noise_scale":0.5}`. Identical, since `n_steps`/`lag` are defaults. `noise_scale` reaches `DFPolicy.sample` (initial noise × 0.5). |
| Evaluator code | Jilu ran `f37177e`. Against this branch: `policy.py`, the simulator and task code are identical. The `df` path differs only by the opt-in `policy_amp` flag, which defaults to fp32 (as here), and a no-op `.float()`. The screen called the evaluator's own `run_episode` with correct job fields (resolution 128, horizon 1795, target 4, `terminate_on_ground=False`, episode seed = scene + 10⁶ × 0). |
| Context and preprocessing | Same code path: 128-px front and side frames tiled, encoder under `amp_dtype()` autocast, 3-frame history padded with the first frame. |
| Scene list | The screen's 32 scenes are exactly the first 32 of the official list (`scene_split`). |
| Software | mujoco 3.13.0, numpy 2.5.3 and torch 2.14.0 match the lock files. |
| Same-stack control | Jilu's official-planner reports (16 scenes × seeds 0/2/3, commit `519abf3`) vs Sarah's local candidate-budget baseline on the **same 48 scene-seed pairs**: Jilu 1.417 vs local 1.354 (seed 0: 1.06 vs 1.06; seed 2: 1.50 vs 1.56; seed 3: 1.69 vs 1.44). This machine reproduces the official planner within noise. |

**Not resolved.** No code, configuration, checkpoint, scene or package difference was found. The deficit is still unlikely to be subset noise:
- With PR #7's distribution (SD ≈ 1.27 boxes per episode), a random 32-of-300 subset has SE ≈ 0.21, so 1.969 is ≈ 3.6 SE below 2.73 (roughly 1 in 5,000).
- Four-box reach of 4/32 against 39.7% is similarly unlikely (≈ 0.2%).

Remaining hypotheses (unproven):
1. Jilu's evaluated file differs from the shared one despite identical metadata.
2. Something specific to this stack (RTX 5090 / WSL EGL rendering, bf16 numerics) that the success-only, 3-frame s4a policy is more sensitive to than c1.
3. An unusually hard first 32 scenes.

**Jilu's original B300 JSON is not on this machine.** The Drive download only contains c1 planner reports. To settle it without new simulations:

1. Ask Jilu for her report file and its SHA256 (her command wrote it to `runs/policy/b300_s4a/s4a.step-010000.df.execute1_generate16_noise_scale0.5.val-t4.wm-smwm-c3-model.seed100035-n300-h1795.json`), plus `sha256sum runs/policy/stage4/s4a/step-010000.pt` and `checkpoints/jepa/smwm-c3/model.pt`.
2. Compare on the exact same 32 scene-seed pairs (`compare_evals.py` pairs on scene and sample seed):
   ```bash
   $PY scripts/compare_evals.py local=presentation_evidence/s4a-planners-full-w8/policy_only.json jilu=<her json>
   ```
   If her 32-pair mean is ≈ 2.7 and ours 1.97, the difference is in the stack or the file, not the subset. If hers is also ≈ 2.0, it was the subset.
3. The first launch below is **B seed 0 only** (`--sample-seeds 0`), which gives our own 300-scene seed-0 number for a full paired comparison with her report before A and C are spent.

---

## 3. Timing and the 3× limit

**What the aggregator does:**

- **Denominator.** The compute ratio is `mean agent_s (configuration) / mean agent_s (official_planner)`. The denominator is fixed to the official baseline planner in the same results tree; there is no option to use C or anything else.
- **Validity.** A ratio is **valid only if every report of both configurations was launched by `launch.py` on the same physical GPU(s) (same uuids), with the same GPU count and the same `--workers`.**
- **Unavailable ratios.** In every other case the ratio, the ≤ 3× verdict and the points are reported as **unavailable** with the reason:
  - another GPU (for example B on the 96 GB GPU against A on the 5090);
  - a different worker count;
  - a mix of sources within one configuration (`agent_s` is never pooled across sources);
  - imported reports;
  - a missing or incomplete A.
- **Paired comparisons.** `compare_evals.py`'s time-ratio column is masked the same way, and those ratios are relative to the comparison's reference, never to the 3× limit.
- **Lock.** Every configuration (including policy-only B) is timing-locked. The first launch in a results tree writes `timing_lock.json` (GPU uuids, count, workers). Later launches refuse other conditions unless `--ignore-timing-lock` is given, and then the aggregator marks their ratio unavailable.
- **Checkpoints.** Reports are also checked against the expected checkpoint SHA256s recorded at launch. Wrong → INVALID; not recorded (`--skip-hash`) → UNVERIFIED. Neither is scored.

**Consequence for GPU allocation.** If B could be our final configuration, its points need a valid ratio, so **B must be timed on the same GPU with the same workers as A.** Hence A, B and C all run on the RTX 5090.

---

## 4. Throughput: WSL memory, workers and benchmark

**How the evaluator uses hardware.**
- `--workers` spawn processes, assigned round-robin to the `--gpus` ids.
- Each worker sets `CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID`, renders headless with EGL, loads its own policy, world model and (for planners) decoded goals, and steps MuJoCo on one CPU core with one torch thread.
- The agent runs on the GPU every 5 control steps. There is no batching across workers.

In the s4a screen (8 workers on this 5090), policy-only episodes took 183 s (25 s in the agent) and goal16 episodes 248 s (98 s in the agent). So simulation on the CPU dominates, and GPU contention grows with the number of planner workers.

**Per-worker resources on this machine:**

| Resource | Value |
|---|---|
| VRAM | Measured peak torch reservation 0.40 GiB per official-planner worker (candidate-budget runs), plus ~0.6 GiB CUDA and EGL context ≈ 1.0–1.5 GiB. 28 GiB free on the 5090, so VRAM allows ≈ 17+ workers: not binding |
| CPU | Ryzen 9 9950X3D, 16 physical cores: ≤ 15 workers |
| RAM | Estimated 3 GiB per planner worker; this is the binding limit |

**WSL memory.** WSL currently sees **31.2 GiB of the 64 GB** (the default 50%), with 8 GiB swap and no `.wslconfig`. That allows about 8 workers, the count used by the screen. To allow about 14 workers, create **`C:\Users\sarah\.wslconfig`** with:

```ini
[wsl2]
memory=48GB      # leaves ~16 GB for Windows, VS Code and the browser
processors=32    # all logical CPUs (the default; explicit for clarity)
swap=16GB        # headroom against an out-of-memory kill; should stay mostly unused
```

To apply it:
1. Wait until no evaluation is running, because this stops every WSL process.
2. Save the file with Notepad.
3. In **PowerShell**, run `wsl --shutdown`.
4. Reopen the Ubuntu terminal (VS Code will reconnect).
5. Check with `free -g` (total ≈ 47) and `nproc` (32).

Revert by deleting the file and running `wsl --shutdown` again. I have not changed any system settings.

**Benchmark (manual, ≈ 15–25 min in total).** It uses `s4a_goal16`, the most promising planner. Each worker count runs 2 × workers scenes for 600 control steps (seed 0) into `runs/final_evaluation_bench/`, never into the official results:

```bash
$PY -m scripts.final_evaluation.bench_workers --config s4a_goal16 --gpus 0 --workers-list 8 10 12 14
```

- **Why these counts:** 8 is the known-good baseline. 14 is the CPU limit (15) minus headroom and the RAM limit after the `.wslconfig` change. 10 and 12 locate the knee.
- **Without the `.wslconfig` change**, use `--workers-list 6 8`; more would risk running out of memory.
- **What it reports:** wall throughput, steady-state throughput, agent seconds per 1000 steps with their inflation relative to 8 workers (GPU contention), measured RAM and VRAM per worker with the largest count RAM allows, and a projected 900-episode time. It recommends the **fewest workers within 5% of the best throughput**, because extra workers that add no throughput only inflate `agent_s`.
- Use that one number for **every** timing-locked launch (A, B, C) in a results tree.

**Rough durations** at 8 workers (upper bounds from the screen): B ≈ 5.7 h, A ≈ 8 h, C ≈ 7.8 h. With CPU-bound scaling to 14 workers, expect roughly 0.6× those times; the benchmark's projection is the better estimate.

---

## 5. Interruptions and resuming

- The evaluator runs one sample seed at a time: `list(pool.map(run_episode, jobs))` over all 300 scenes.
- It writes that seed's JSON only when all 300 episodes have finished, and finished episodes are kept only in memory until then.
- **Partial seeds cannot be resumed** without changing the evaluator or splitting `--scenes` (which would depart from the official command), so neither is done.

**What is lost on an interruption** (Ctrl-C, crash, reboot, `wsl --shutdown`, or any episode raising an exception):
- all finished episodes of the seed in progress, up to 300 episodes. At 8 workers that is up to ≈ 2.6 h for A or C and ≈ 1.9 h for B.
- Completed seeds' JSON files are untouched.

**What a rerun does:**
- Rerunning the same command passes only the seeds without a report (for example `--sample-seeds 2 3`) and restarts the interrupted seed from its first scene. Episodes are seeded by scene and sample seed, so results do not depend on which seeds share a process.
- A report half-written by a crash is unreadable JSON. The launcher then refuses to start until you move it aside, so nothing is silently overwritten.
- Reports from a different config, policy, world model, goals or protocol in the same directory also stop the launch.
- A per-configuration lock prevents concurrent launches.

To limit exposure, run in `tmux`, avoid `wsl --shutdown` during runs, and optionally stage one seed at a time with `--sample-seeds`.

---

## 6. Reusing Jilu's seed-0 report

`launch.py import-report` copies a report produced elsewhere, byte for byte, into a configuration directory, with an `imports/<time>/import.json` provenance record. Then `run` evaluates only the missing seeds (2 and 3). It refuses the report unless:

- its `kind` and `config` match the registry **exactly** (B = PR #7's config);
- task, split and scene list are official (`seeds` 100035…103240, 300 distinct scenes, no duplicates);
- its `code` is a commit verified equivalent for that kind (`f37177e` is);
- the **SHA256s Jilu supplies** for her policy and world-model files equal the expected ones.

Its `agent_s` stays labelled with Jilu's hardware (RTX 4060 Laptop, 2 workers) and is never compared or pooled with timings here.

**Recommendation: do not import it for the official B result yet.**
1. Until the discrepancy in §2 is explained, seed 0 from Jilu's machine and seeds 2 and 3 from ours could come from evaluation environments that score this policy differently. Pooling them would make an invalid 900-episode number.
2. An imported seed makes B's timing mixed, so **B's compute ratio and points become unavailable**. If B might be the final configuration, run all three of its seeds on the 5090.

Use her report for the paired diagnostic in §2. Import it only if that diagnostic shows the two stacks agree and B is clearly not the final configuration:

```bash
$PY -m scripts.final_evaluation.launch import-report --config s4a_policy --report <her json> \
  --policy-sha256 <hers> --world-model-sha256 <hers> --timing-gpu "NVIDIA GeForce RTX 4060 Laptop GPU" \
  --timing-gpu-count 1 --timing-workers 2 --note "Jilu PR #7 B300 seed 0" --dry-run   # then without --dry-run
```

---

## 7. Metric

The workflow uses the **original Mean boxes**, unchanged:

- `StackTaskEnv.step` sets `info['placed']` = the support-graph tower count in the goal zone minus the starting count. Boxes side by side do not count.
- The evaluator's `max_placed` is its **peak** over the episode, and `summary['mean_max_placed']` is the mean of that over the seed's 300 episodes. That is the README's "Mean boxes" ("average peak number of stacked boxes") behind 1.27 and 1.41.
- `aggregate.py` reads `summary['mean_max_placed']` from each report and checks it against the episode list. It averages the three seeds, which equals the mean over all 900 episodes because every seed has 300.
- `final_count` and `success` are shown only as secondary columns. There is no independent implementation of the metric.

---

## 8. Required files

Paths are relative to the main checkout (`--data-root`). Hashes are checked before every launch.

| Key | Default path | SHA256 |
|---|---|---|
| official policy | `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` | `8e1e0cea…88f3` (HF @ 4719eb8) |
| world model | `checkpoints/jepa/smwm-c3/model.pt` | `26590118…21aa` (HF @ 4719eb8) |
| goals | `dataset/goals/scripted-val300-every80/goals.npz` | `806baf20…a965` |
| s4a policy | `assignment/training/shared_data/step-010000.pt` | `97ee842d…b338` |

All four are present on the 5090 machine. The launcher sets `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`, and refuses to start if torch cannot use CUDA.

---

## 9. Commands

```bash
cd /home/sarah/projects/cis6280-final-project/.worktrees/final-eval
git pull   # if the branch was updated elsewhere
PY=/home/sarah/projects/cis6280-final-project/.venv/bin/python

# checks (no simulation)
$PY -m unittest tests.test_final_evaluation -v
$PY -m scripts.final_evaluation.launch list
$PY -m scripts.final_evaluation.launch hardware --gpus 0 --software
$PY -m scripts.final_evaluation.launch run --config required --gpus 0 --workers 8 --dry-run

# (after applying .wslconfig) choose the worker count
$PY -m scripts.final_evaluation.bench_workers --config s4a_goal16 --gpus 0 --workers-list 8 10 12 14
W=8   # replace with the benchmark's recommendation; keep it fixed for A, B and C

# RTX 5090, in this order, inside tmux
$PY -m scripts.final_evaluation.launch run --config s4a_policy --sample-seeds 0 --gpus 0 --workers $W   # B seed 0: discrepancy check
$PY -m scripts.final_evaluation.launch run --config official_planner --gpus 0 --workers $W              # A
$PY -m scripts.final_evaluation.launch run --config s4a_goal16 --gpus 0 --workers $W                    # C
$PY -m scripts.final_evaluation.launch run --config s4a_policy --gpus 0 --workers $W                    # B seeds 2, 3

# results
$PY -m scripts.final_evaluation.aggregate
```

After the first launch, compare B seed 0 with Jilu's report (§2). If it is still far below 2.73, pause and resolve it before spending about 16 h on A and C. C's value depends on the same s4a policy.

**96 GB GPU (optional, not needed for A, B, C).** Use its own results tree there and keep it out of the timing comparisons:

- **Cross-hardware diagnostic:** `run --config s4a_policy --sample-seeds 0` there. If it gives ≈ 2.7 while the 5090 gives ≈ 2.0, the deficit is stack-specific. Outcome only.
- **Optional experiments (D, D2, D3, R):** their scores are valid, but their compute ratios stay unavailable unless A is also run there with the same `--workers` (its own `official_planner` in that tree).
- Never split A from B or C across GPUs.
- Aggregate several trees with:
  ```bash
  $PY -m scripts.final_evaluation.aggregate --root rtx5090=runs/final_evaluation --root gpu96=<copied tree>
  ```
  Ratios are computed only within a tree.

---

## 10. Outputs

```
runs/final_evaluation/                      (gitignored)
  timing_lock.json                          GPU uuids, names, count and workers fixed by the first launch
  <config>/
    <evaluator name>.json                   ORIGINAL evaluator reports, one per sample seed
    launches/<UTC>/command.sh               exact command with cd and env
    launches/<UTC>/launch.json              config, command, seeds, checkpoint SHA256s, git commit, hardware, workers,
                                            reports produced
    launches/<UTC>/stdout.log, stderr.log
    imports/<UTC>/import.json               only for imported reports
  aggregate/results.csv, results.md, experiment_a_paired.md
```

## 11. Mapping to the report

| Report item | Output |
|---|---|
| Official score and points | `results.md`: C (or the best **official** row with a **valid** ratio ≤ 3×) |
| Compute-limit compliance | `results.md`: compute ratio vs A on the same GPU and workers, and its basis |
| Comparison with 1.27 and 1.41 | Δ columns (A re-measures 1.41 on our hardware) |
| Experiment A (world-model ranking) | `experiment_a_paired.md` §1, B vs C: Δ, 95% CI, W/T/L |
| Planner modification vs original planner | `experiment_a_paired.md` §2 (only if D, D2 or D3 were run) |
| Training-track policy gain | B vs 1.27 (and vs R if run), plus PR #7's ablations |
| Reproducibility | `command.sh`, `launch.json`, original evaluator JSONs, `timing_lock.json` |

The rubric text is not in the repository; this mapping follows the evaluation instructions.

## 12. Integrity

- **Inputs:** the deployed agents use only the tiled wrist-camera frame passed to `step()` and the released subgoal images. The evaluator selects the subgoal images per scene, exactly as for the official planner.
- **No simulator access:** the agent modules import only numpy, torch and the model loaders.
- **Seeds:** the episode seed reaches the agent only through `agent.reset(seed)`, which seeds the sampler's random generator.
- **Not on this branch:** Sarah's state restoration, oracles, extended rollouts and replay tool. Nothing in the evaluated code imports them.
- **Evaluator and metric are unchanged.**
- **Disclose:** the C and D choice came from a screen on the first 32 official scenes (seed 0), which is mild selection on evaluation scenes. Jilu's policy and noise choices used scenes outside B300 (from 103242 and 103548).

## 13. Remaining blockers

1. **The s4a discrepancy (§2)** needs Jilu's B300 JSON and her checkpoint SHA256s, or the staged B seed-0 run.
2. **The 96 GB machine** needs the branch (pushed), the four files at the same relative paths (or `--data-root` and path flags), and `scripts/setup.sh`.
3. **Worker counts above 8** require the `.wslconfig` change and a benchmark run.
