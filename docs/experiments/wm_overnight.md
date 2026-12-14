# Priority overnight workflow (teacher at 5,000 steps)

Implementation only. No script, training, evaluation, benchmark or tests were executed by the
assistant. Run the command below yourself. It does not modify official evaluator semantics.

## Launch

    tmux new-session -s wm-overnight 'bash ~/projects/cis6280-final-project/.worktrees/wm-strategies/scripts/wm_experiments/run_overnight.sh'

Detach with Ctrl+B, then D. Closing the terminal is fine; Windows sleep/reboot or shutting down
WSL will still interrupt the run. Keep Windows awake through normal power settings.

Reconnect:

    tmux attach-session -t wm-overnight

Read progress without attaching:

    tail -n 60 "$(ls -t ~/projects/cis6280-final-project/runs/wm-overnight-priority-v1/logs/driver-*.log | head -1)"

Driver logs print the exact per-evaluation console.log path. Those evaluator logs may stay quiet
until a full sample seed finishes; no continuous GPU monitoring or keep-alive process is used.

After an interruption, if the tmux session is gone, use the launch command again. If its pane
shows an exited process, resume it with:

    tmux respawn-pane -t wm-overnight:0.0 'bash ~/projects/cis6280-final-project/.worktrees/wm-strategies/scripts/wm_experiments/run_overnight.sh'

This refuses a live pane; it does not kill a running job. If a live workflow is waiting normally,
attach instead. A file lock also rejects duplicate workflow instances.

## Fixed scope and protocol

1. Validate/read the eight completed reports under
   runs/dev_eval/wm-planners-20261212-154104, and the official A/B reports.
   Produce all paired differences, 10,000-resample 95% bootstrap intervals and win/tie/loss
   counts, including s4a policy-only and agent time relative to matched official A episodes.
2. Run original/released, sequential/released and sequential/teacher-final at step **5000**,
   on the next 64 entries in the evaluator's actual official validation list.
   The original reports must equal the first 64 entries (last observed scene 100636).
   New scenes come from entries 64:128, never an arithmetic start-seed increment.
3. Analyze original 64, confirmation 64 and combined 128 separately.
4. Apply the fixed rule below and save selected.json plus selection.md.
5. Evaluate the chosen configuration on all 300 official scenes and sample seeds 0,2,3,
   sequentially. Reuse official results only after exact episode/configuration, artifact hash,
   evaluator commit and physical GPU/worker provenance checks.
6. Produce official aggregate and per-seed metrics, distributions, paired comparisons, plots,
   Experiment A with/without-WM evidence, Experiment B development ablations and REPORT.md.

s4a step-010000, noise_scale .5, candidates16, generate16, execute1, tau .25, sample seed0
for development, horizon1795, target4, validation split, GPU0 and **10 workers** are fixed.
Policy-only fallback uses the existing df configuration without artificial planner arguments.
Only world model and original/sequential planner kind vary. No training, 1k teacher run, noise-MPPI,
elite search, reserved offline test or future instructor-held-out evaluation is included.

Checkpoint verification loads CPU weights only at manual launch, checks step5000 and frozen
encoder/projector, verifies original-loader compatibility, and records SHA256 in protocol.json.
All evaluations use the same pinned teacher final.pt if teacher is selected. Checkpoints and
goals are rehashed before new launches. Pin changes or code changes stop a restart.
The training environment is not altered and no datasets or policies are downloaded.

## Numerical selection rule, frozen before confirmation

Eligible: verified configuration/artifacts; mean agent_s / matched official A <=3 separately
on development, confirmation and combined128. New timing requires the baseline's physical GPU
UUID and workers10. Missing official baseline provenance is fatal, never assumed.

A convincing improvement means ALL of:
- positive paired mean peak-box gain on each of the two subsets;
- combined128 paired mean gain >= **0.10 boxes**;
- combined128 paired bootstrap 95% interval lower bound > **0**.

Apply this hierarchy:
1. Prefer sequential/released to original/released only if it convincingly improves on it
   (or the original configuration is ineligible).
2. Upgrade sequential/released to sequential/teacher only if teacher convincingly improves on
   sequential/released. Otherwise keep the simpler released world model.
3. Retain the resulting planner only if it convincingly improves on eligible s4a policy-only.
   Otherwise choose policy-only.
4. If the usual comparator is ineligible, choose the eligible non-teacher fallback with the
   highest combined mean. Exact ties prefer policy-only, original, then sequential/released.
   Teacher still requires its convincing-improvement test. No eligible option stops the workflow.

Numerical rule and selections are immutable within this output root. Do not change them in
response to confirmation results. The teacher's original development advantage is only .0625,
so it requires a stronger confirmation gain to pass the .10 combined threshold.

This rule deliberately gives up small, inconclusive leads. Compute uses agent_s, not total wall
time. The final900 ratio is checked again; if it exceeds3, reports are saved and the workflow
ends with a failure rather than claiming compliance or silently switching winners.

## Reports and provenance

Default persistent root: ~/projects/cis6280-final-project/runs/wm-overnight-priority-v1

- protocol.json, SELECTION_RULE.md: fixed rules, checkpoint hashes, exact inference settings,
  GPU UUID, evaluator and orchestration commits.
- historical-inputs.json, reference-A.json, reference-policy.json, scene-split.json: pinned
  existing reports and true episode cohorts.
- development-confirmation/: immutable per-attempt launch.json, command.sh, console.log,
  original evaluator results and checksummed complete.json receipts.
- official/: new official runs, separated from development. Reused reports stay in their
  original locations and are referenced by hash in official-results.json.
- analysis/development-eight, development, confirmation, combined-128: report.md, metrics.csv,
  paired.csv, analysis.json, mean/success/compute/distribution PNGs.
- analysis/official-900 and official-seed-0/2/3: aggregate/per-seed results. CSVs include peak
  and final stack-height distributions, ground-fall frequency, success, agent_s, and differences
  against published 1.27/1.41 (unpaired contextual comparisons).
- analysis/experiment-A*: with/without-WM evidence. When complete official C exists, reuse it.
  Otherwise development evidence is explicitly labeled; no additional official ablation runs.
- analysis/experiment-B: all eight controlled development ablations plus corresponding A/B.
  No missing official ablations are invented or substituted with development data.
- selected.json and selection.md: final choice, paired evidence, exclusions, model/policy hashes
  and exact settings to retain for later instructor-held-out evaluation.
- REPORT.md, reproduce.sh, finished.json: final deliverables.
- logs/driver-*.log, failure-*.json: timestamped progress/failure records.

No old evaluator JSON, checkpoint or result directory is overwritten. Derived analysis files
are deterministically regenerated from pinned inputs on restart. Interrupted evaluations retry
in a fresh attempt directory; a valid complete report can be recovered if its parent wrapper
was interrupted just after the evaluator wrote it. Restart granularity is a completed sample
seed; the official evaluator does not save individual completed episodes mid-seed.

## Important evidence limits

The eight historical direct-evaluator JSON files do NOT contain launch-time checkpoint hashes,
GPU UUIDs or worker counts. Their current model paths/hashes, training steps, frozen tensors,
timestamps, code and configuration are checked and frozen; the GPU0/workers10 timing context
comes from the user's supplied launch command. This is **retrospective identity/timing
verification**, not proof that the bytes could never have changed since that run. This limitation
is recorded, not hidden. Confirmation records those facts before launch and checks physical
GPU identity against the original official timing manifest.

Corresponding s4a policy-only episodes can be reused with frozen-encoder candidate models:
the policy-only controller never calls the predictor, and the encoder/projector are bit-identical.
The original and confirmation cohorts remain separate in every analysis. Combined128 includes
selection data; official300 also overlaps development. Neither is an independent instructor
held-out test. Bootstrap intervals are descriptive, unadjusted for selection and multiple tests.
With multiple sample seeds, bootstrap resamples scene clusters, retaining within-scene dependence.

## Reliability and runtime

Requires existing verified A and B official results at all seeds, correct original checkpoint
hashes and goals, the final-eval worktree with assets/sharpa, clean evaluator tracked files,
a working .venv and tmux. Minimum free disk20GiB. Before each new evaluation the script checks
nvidia-smi compute processes, GPU utilization/memory, and obvious competing evaluator/trainer
processes (WSL can omit GPU process listings). Unobservable or busy GPU status stops the run;
nothing is killed, and no override is used. These are prelaunch checks, not a guarantee against
another user starting a job mid-evaluation.

Estimates based on the user's measured ~34–35 minutes per64-scene planner run:
- Stage1: 2–10 minutes (CPU hashing/analysis/figures).
- Stage2: 3 × ~34–35 minutes, about 1.7–2 hours.
- Stage3: 2–10 minutes.
- Stage4: under a few minutes.
- Stage5: ~8–9 hours for a new900-episode planner result, or minutes if the selected configuration
  has complete verified official results. Reuse is per seed, not all-or-nothing.
- Stage6: 3–15 minutes.
- Total: roughly **10–12 hours if a new planner wins**, or **2–3 hours if official results can be reused**.

No execution or tests were performed during implementation. A provided regression test file is
for later manual execution only; this is not a claim that the unattended runtime has been tested.

### Resuming after a missing seed-0 launch-provenance error

An interrupted historical launcher may have written a complete report and stdout summary
without finalizing its `new_reports` manifest. Recovery requires the original clean evaluator
commit, the requested sample seed and output directory, a matching complete stdout summary,
and a later launch's `completed_before` receipt for that exact report. The usual checkpoint
hash, physical GPU, worker-count, configuration and full scene-set checks still apply.
Evidence hashes are saved under `recovered-provenance/`; historical files are not modified.

Orchestration repairs may change the driver commit. The original protocol is retained,
all scientific settings and artifact hashes must still match, and each invocation records
its current driver commit and source hash under `orchestration-revisions/`.

If the named tmux session has a dead pane, manually resume with:

```bash
tmux respawn-pane -t wm-overnight:0.0 'bash ~/projects/cis6280-final-project/.worktrees/wm-strategies/scripts/wm_experiments/run_overnight.sh'
tmux attach -t wm-overnight
```

This retains verified reuse and does not rerun the completed policy baseline. Recovery
tests were authored but not executed.


## Final selection update (December 14)
The user selected sequential + released after the additional complete 900-episode evaluations. See [final_submission/README.md](final_submission/README.md) and final_submission/final_selection.json. The earlier workflow policy-only selection remains historical evidence; held-out evaluation is pending.
