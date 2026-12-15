# Diagnostics (all preliminary)

Small studies asking whether the world model is a useful planning signal. They are development evidence,
not official results. Rows EXP-0105 to EXP-0111 and EXP-0131 in [`../experiment_manifest.csv`](../experiment_manifest.csv).
Raw outputs are archived under `../preliminary/` (`results/preliminary`, in `results_archive.tar.gz`) (per-branch records in `preliminary/history/`) and
[`../planner_experiments/archive/presentation_evidence/`](../planner_experiments/archive/presentation_evidence/) (figures and key CSVs,
including [`PRESENTATION_EVIDENCE.md`](../planner_experiments/archive/presentation_evidence/PRESENTATION_EVIDENCE.md)).

| ID | Study | Size | What it asked |
|---|---|---|---|
| E01 | Baseline notebook demonstration | 1 scene, 2 episodes | Does the baseline planner run end to end? |
| E02 | Pretrained prediction / ranking / oracle pilot | 5 scenes x 2 seeds, 25 states, 400 candidates | How accurate are predictions, and does the model's ranking agree with the best candidate? |
| E03 | Early-state window sensitivity | 3 scenes, 64 trajectories | Does prediction/ranking quality depend on prediction window length? |
| E04 | Near-release state timing | 2 scenes, 64 trajectories | Same question near the release of a box |
| E05 | Offline trajectory scoring | 8 states, 128 candidates, 5 alphas | Does scoring whole trajectories instead of the last latent help? |
| E06 | Offline failure timeline | 1 state, 16 candidates | When in a failing episode does the planner's choice go wrong? |
| E07 | Paired continuation | 1 endpoint, 2 arms | Do different candidate choices lead to different physical outcomes? |
| EXP-0131 | Contact-aware loss feasibility | 628 on-policy shards audited | **Blocked.** No shard has contact supervision or saved simulator states; nothing was implemented, trained or evaluated. |

These studies are descriptive. Sample sizes are 1 to 8 scenes, so none supports a significance claim. Evidence-quality grades
per study are in the manifest `notes` column and in the presentation evidence document.
