# Contact-aware predictor finetuning: feasibility audit (December 14, 2026)

## Decision: blocked before implementation or training
The requested experiment requires reliable event supervision that is absent from the available
on-policy training data. Do not interpret this as a measured negative result for contact weighting.
No contact-weighted model was trained, no tests/smoke runs were executed, and no evaluations or
data collection were launched. Existing jobs, checkpoints, results and uncommitted work were preserved.

The explicit stop rule in the request (stop if the experiment is infeasible before submission)
takes precedence over proceeding with an unlabelled or unmatched experiment.

## Research question and proposed method
Would allocating predictor accuracy to grasp, contact, release and destabilization transitions
improve stacking relative to a matched uniform-loss predictor?
Proposed loss: sum(valid * weight * latent_MSE) / sum(valid * weight), where event weights
are max(1, applicable grasp/contact/release weights of 3, destabilization weight of 5).
Labels must correspond to the entire executed action block leading to each target latent,
for every sampled state, candidate and horizon step. Missing supervision is unknown, not free space.
Retain the existing auxiliary objectives and frozen encoder/projector; do not alter inference.

Current strategy functions in assignment/training/training/wm_strategies.py average latent
error over the batch before returning horizon errors. A correct future integration must keep
per-example/per-horizon errors until weighted reduction; multiplying already averaged horizon
losses would not implement event-specific weighting.

## Dataset evidence
Read-only ZIP-directory inspection covered all 628 local NPZ shards in dataset/onpolicy-smwm-c3.
Every shard has exactly:
chunks.npy, ctx.npy, goal.npy, past.npy, seed.npy, step.npy, tgt.npy.
There are no explicit events, validity/contact masks, box poses, velocities, support graphs,
RGB recordings, or serialized simulation states in these shards.
No privileged.npz files were found under the local dataset directory.

collect_onpolicy.py documents:
- ctx: context latent observations;
- past: preceding normalized action blocks;
- chunks: K candidate action sequences, 16 blocks each;
- tgt: latent observations after each candidate block;
- seed, step, goal: identifiers.
Its save/restore snapshot is used in memory to branch candidate rollouts. flush() writes only
the seven fields above; snapshots and transient candidate RGB frames are not persisted.

seed and step do not specify the preceding full executed trajectory or simulator state.
Re-simulating from seeds would require reproducing the historical collection policy,
normalization, software, random generator consumption and trajectory exactly, then verifying
alignment against the stored targets. That is new simulation/reconstruction work, not a
reliable metadata-only recovery. Latents/actions alone cannot establish physical contact,
release, or support-graph collapse. No action-threshold or latent-jump pseudo-labels were used.

docs/SHARPA_VARIED_BOXES.md describes a DIFFERENT richer dataset format containing
observations.npz, privileged.npz and intervention metadata. Its documentation does not mean
those fields exist in the on-policy shards. Mode names and generic failure labels are not
verified contact/collapse labels, as the documentation explicitly warns.

## Existing result and runtime context
Completed official validation (300 scenes x sample seeds 0,2,3), updated s4a policy:
- sequential + released smwm-c3: mean peak boxes 2.4344; success 21.11%; compute ratio 0.967.
- sequential + teacher final.pt at 5000 steps: 2.3878; success 18.22%; ratio 0.974.
- policy-only: 2.2889; success 18.11%; ratio 0.190.
Source: runs/wm-overnight-priority-v1/two-configs-official/analysis/report.md.
The best observed combination uses the RELEASED predictor, not a fine-tuned Stage 4 predictor.
This audit does not change selected.json or freeze a final submission configuration.

The existing four core methods are self forcing, teacher forcing, scheduled sampling and
diffusion forcing, with additional schedule/objective variants in the 15-variant study.
Stored settings include batch64, seed0, LR1e-4, warmup250, horizon16, FP32 and a 5000-step schedule.
Screening stopped at1000 and selected variants extended to5000. Training is measured in minutes;
simulation evaluation dominates the deadline budget.

Existing 300-scene sequential seed runs take approximately 2h37m:
900 episodes about 7h50m per configuration.
Two models x90 paired diagnostic episodes: approximately 1h34m.
Thus screening plus one official run alone requires about 9h24m, excluding collection, labels,
training, offline diagnostics, video production, debugging and final report preparation.
The inspection was around 14:03 America/New_York on December14. Exact course cutoff is unknown;
even a midnight deadline leaves less than ten hours.

At inspection the RTX5090 showed ~3.2GB allocated and 9% utilization, with no evaluator/trainer
in the process listing. No process was modified or terminated. Availability is only a snapshot.

## Additional collection cost and requirements
No honest measured collection estimate is available for a NEW labelled rollout schema.
The evaluator throughput is not a contact-dataset collector benchmark.
A planning lower bound at evaluation throughput is ~16 minutes for 30 ordinary episodes,
but branching K candidates x16 blocks at retained anchors adds substantial simulation and
encoding work and cannot be budgeted as 30 ordinary evaluations.
A small collection pilot would be needed to measure seconds per labelled anchor, disk footprint
and event frequency before setting a dataset size. That pilot and subsequent collection were
not launched because the downstream evaluation budget already consumes the deadline.

A future collector must save per-transition event labels and validity, record label definitions,
capture contact changes within blocks (not only block endpoints), and validate label alignment.
Distinguish closure commands, actual contact onset, release, and verified tower destabilization.
Collect matched training and separate non-official development data; keep validation unfiltered.
Both uniform and weighted controls must use identical data/initialization/schedules.
Never pass privileged training labels/state to the policy or planner during evaluation.
Course permission for the exact privileged supervision should be established and disclosed.

## Submission recommendation and limitations
Preserve the completed best model and official results. Treat contact-aware loss as proposed
future work or an explicitly blocked feasibility investigation, not an implemented contribution.
No contact-event histograms, weighted losses, contact-specific metrics, videos, checkpoints,
improvements or official contact-aware results exist from this task.
Do not substitute final stable count for stable tower height without defining/measuring it.
The instructor-held-out set is separate from code test splits and official validation.

## Changed files and AI disclosure
Only this audit and its machine-readable companion were added on the isolated
sarah/contact-aware-feasibility branch based on f4a1065.
Codex inspected repository code, NPZ member names, existing results and hardware/process state,
and authored this feasibility assessment. It did not execute an experiment.
