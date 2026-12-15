# Offline trajectory scoring: feasibility check

The requested eight-state analysis is blocked by missing intermediate predicted latents for all four pre-release states. No scoring experiment, model inference, sampling, simulation, or baseline modification was performed.

The four early states have predicted arrays (16 candidates, 16 future blocks, 192 latent features) in results/pilot/traces. Their goals and observed 8/16/24s outcomes are available.

The four pre-release states have goals, normalized candidate chunks, real latent context, preceding actions, and terminal predicted squared-L2 distances in results/state_timing/collected/states. Their evaluation traces contain actual latents, counts, heights, retention and continuation actions, but no predicted arrays. The matching smoke archives also do not contain predictions. See inventory.json for the inspected archives.

extended_jobs.py computes intermediate predictions transiently, but its trace writer saves the simulator data dictionary without the prediction tensor. Actual latents and prediction-error summaries cannot recover predicted latent vectors or their per-step goal distances uniquely. Substituting them would use hindsight and change the requested objective.

This blocks the requested investigation of s100038-r0-t00630-timing and any full-sample alpha recommendation. No partial-data regret plot or fabricated CSV is provided. Retain the baseline pending evidence; no conclusion about trajectory-aware scoring is available.

Smallest additional step, requiring approval: load the existing pretrained world-model checkpoint and run the existing predict utility once per missing state, batching its 16 saved candidate chunks and using its saved context and past actions. Save four prediction arrays of shape (16,16,192) in a new output folder. Verify the resulting terminal squared-L2 goal distances and argmins against the saved baseline scores. No encoder image inference, policy sampling, simulator rollout, or training is required. Then perform the requested deterministic offline alpha sweep, aligning candidates by state ID and source_candidate identifiers and reusing all observed outcomes.

Prediction horizon remains eight seconds. The 8/16/24-second simulator outcomes are solely evaluation labels. The baseline metric is summed squared distance on unnormalized predicted encoder latents, with GPU float32 reduction used for baseline fidelity.
