"""Compare reused early-state outcomes with the final placement-timing run."""
import argparse
import json
from pathlib import Path
import numpy as np
from assignment.training.planning.sarah.experiments.core.extended_metrics import aggregate,select_window
from assignment.training.planning.sarah.experiments.core.io import digest,write_json
from assignment.training.planning.sarah.experiments.core.report import csv_table

def build(out,early,source=None):
    source=source or out
    out.mkdir(parents=True,exist_ok=True)
    state_rows=[];candidate_rows=[];source_hashes={}
    for cohort,folder in [("early",early),("pre_release",source/"evaluation")]:
        for path in sorted((folder/"evaluated").glob("*.json")):
            if (folder/"failures"/path.name).exists():raise ValueError("Failed state: "+str(path))
            doc=json.loads(path.read_text());source_hashes[str(path)]=digest(path)
            timing=doc.get("selection",{}).get("placement_timing",{})
            for state in doc["states"]:
                row=dict(state,cohort=cohort,placement_phase=timing.get("placement_phase","earliest_qualifying"),
                    lead_seconds=timing.get("lead_seconds"),
                    goal_ranking_correlation_8s=doc["original"]["ranking_correlation"])
                candidates=[dict(c,cohort=cohort,placement_phase=row["placement_phase"])
                            for c in doc["candidates"] if c["seconds"]==state["seconds"]]
                row["has_improving_candidate"]=any(c["improves"] for c in candidates)
                row["failure_only_differences"]=row["informative"] and not row["has_improving_candidate"]
                row["initial_member_loss_fraction"]=float(np.mean([
                    c["initial_members_retained"]<row["initial_count"] for c in candidates]))
                row["selected_advantage_over_candidate_mean"]=row["selected_count"]-row["mean_final_count"]
                state_rows.append(row);candidate_rows.extend(candidates)
    if len(state_rows)!=24:raise ValueError("Expected four states in each cohort at three windows")
    comparison=[]
    for cohort in ("early","pre_release"):
        rows=[r for r in state_rows if r["cohort"]==cohort]
        for g in aggregate(rows):
            group=[r for r in rows if r["seconds"]==g["seconds"]]
            g.update(cohort=cohort,improving_states=sum(r["has_improving_candidate"] for r in group),
                failure_only_states=sum(r["failure_only_differences"] for r in group),
                initial_member_loss_fraction=float(np.mean([r["initial_member_loss_fraction"] for r in group])),
                goal_agreement_8s=float(np.mean([r["goal_oracle_agreement_8s"] for r in group])),
                mean_final_prediction_mse_8s=float(np.mean([r["final_prediction_mse_8s"] for r in group])),
                mean_prediction_mse_8s=float(np.mean([r["mean_prediction_mse_8s"] for r in group])),
                mean_goal_regret_8s=float(np.mean([r["goal_oracle_regret_8s"] for r in group])),
                mean_goal_ranking_correlation_8s=float(np.mean([r["goal_ranking_correlation_8s"] for r in group])),
                selected_advantage_over_candidate_mean=float(np.mean([
                    r["selected_advantage_over_candidate_mean"] for r in group])))
            comparison.append(g)
    selected=select_window([g for g in comparison if g["cohort"]=="pre_release"])
    csv_table(out/"states.csv",state_rows);csv_table(out/"candidates.csv",candidate_rows)
    csv_table(out/"comparison.csv",comparison)
    summary=dict(new_states=4,new_scenes=2,new_episode_origins=4,new_candidate_trajectories=64,
        reused_early_states=4,selected_window_seconds=selected,comparison=comparison,source_hashes=source_hashes)
    write_json(out/"summary.json",summary)
    selection=json.loads((source/"selection.json").read_text())
    lines=["# Final state-timing diagnostic","",
        "Four new states were selected 1.0-1.4 seconds before a recorded hands-free connected-tower count increase. "
        "Each manipulated box was already supported by the tower while still in hand contact. "
        "These are retrospective late placement/release observations, not automatically detected generic attempts. "
        "The four original early-state evaluations were reused without resimulation.","",
        "## Selection evidence","",
        "| Scene / seed | Step | Initial boxes | Existing phase label | Seconds before release/count increase | Horizontal distance (cm) | Post-transition observations |",
        "|---|---:|---:|---|---:|---:|---:|"]
    for r in selection["states"]:
        lines.append(f'| {r["scene"]} / {r["sample_seed"]} | {r["target_step"]} | {r["initial_count"]} | '
                     f'{r["placement_phase"]} | {r["lead_seconds"]:.1f} | {100*r["horizontal_distance_m"]:.2f} | '
                     f'{r["observed_post_transition_steps"]} |')
    lines+=["","The existing simulator labels two states placing and two touch. We retain those labels: "
        "touch does not establish a multi-finger grasp. Selection additionally checks an existing tower, "
        "hand contact on the newly joining object, horizontal distance <=12 cm, and bottom-to-tower-top "
        "distance within 15 cm. Observed distances were much smaller (see selection.json). "
        "Three prefixes end before five observations after release, so their transition persistence "
        "is right-censored; this is not a terminal stability claim.","",
        "## Window comparison","",
        "| Cohort | Seconds | Distinguishable states | States with improvement | Failure-only distinct states | Improving candidates | Decreasing candidates | Informative oracle agreement | Mean task regret | Changed pair relations vs 8s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in comparison:
        agreement="undefined" if g["informative_oracle_agreement"] is None else f'{g["informative_oracle_agreement"]:.1%}'
        lines.append(f'| {g["cohort"]} | {g["seconds"]:g} | {g["informative_states"]}/4 | '
            f'{g["improving_states"]}/4 | {g["failure_only_states"]}/4 | {g["improving_fraction"]:.1%} | '
            f'{g["decreasing_fraction"]:.1%} | {agreement} | {g["mean_regret"]:.3f} | {g["changed_pair_fraction"]:.1%} |')
    lines+=["",f"Shortest window meeting the 50% heuristic among new states: **{selected if selected is not None else 'none'}**"
            +(" seconds." if selected is not None else "."),
        "Any-outcome differentiation and successful count increases are reported separately. "
        "Failure-only means distinct final counts without any candidate above the initial count; "
        "it does not prove physical collapse. Member retention and transient loss are separate CSV fields. "
        "All-tied states are excluded from informative oracle agreement.","",
        "## Eight-second model diagnostics","",
        "| Cohort | Mean final latent MSE | Mean MSE across prediction horizon | Goal-oracle agreement | Mean goal regret | Mean goal rank correlation |",
        "|---|---:|---:|---:|---:|---:|"]
    for g in comparison:
        if g["seconds"]==8:
            lines.append(f'| {g["cohort"]} | {g["mean_final_prediction_mse_8s"]:.6f} | {g["mean_prediction_mse_8s"]:.6f} | '
                f'{g["goal_agreement_8s"]:.1%} | {g["mean_goal_regret_8s"]:.4f} | {g["mean_goal_ranking_correlation_8s"]:.4f} |')
    lines+=["","## Validation and protocol","",
        "The real pretrained checkpoints are identified in audit.json and collection/evaluation manifests. "
        "The obsolete world-model path embedded in the policy is explicitly overridden. "
        "Independent audit checks exact regenerated diffusion samples, real image encodings, policy context, "
        "preceding action blocks, clipping/normalization and world-model scores. "
        "All four source endpoints and all newly saved states passed exact physics/RGB replay. "
        "A two-candidate smoke test at 8/8.5s repeated candidates in reverse order before the full run. "
        "The simulator/alignment/selection test suite passed 24 tests.","",
        "The unchanged baseline generates 16 candidates once per new state. They span 16 five-action blocks "
        "(8 seconds); the world model predicts only those blocks. Each candidate then continues to 24s using "
        "the same pretrained LatentPolicyAgent, replanning every 0.5s, with the existing common per-state "
        "continuation seed. Windows share trajectories. New candidate sampling uses the existing deterministic "
        "diagnostic seed scheme (root seed 20261113); historical early candidates retain their original "
        "episode RNG state. Thus sampler settings match, but this is not a paired identical-noise intervention.","",
        "## Limitations and stopping rule","",
        "This is a descriptive comparison of four selected states per cohort. The new set has three "
        "one-box states and one two-box state, across only two scenes; the early set has two one-box, "
        "one two-box and one three-box state across three scenes. States were selected using hindsight "
        "from observed successful count transitions. Scene, stack height, sampling realization and phase "
        "are confounded. Differences do not establish causation. Final connected-tower count is coarse "
        "and excludes hand-contact objects; a count gain here can reflect releasing an already-supported "
        "box. Neither count gain nor the source transition proves settled terminal success.","",
        "Do not infer policy capacity or objective misalignment solely from tied outcomes or goal regret. "
        "The selected-versus-average candidate advantage is descriptive, not a deployed episode success "
        "rate. No planner improvement, training, extra scenes, >24s rollout, commit or push follows this run.","",
        "## Runtime, errors and files",""]
    for path in sorted(source.glob("*-runtime.json")):
        d=json.loads(path.read_text());lines.append(f'- {path.stem}: {d["elapsed_seconds"]:.3f}s, exit {d["exit_code"]}.')
    lines+=["","The initial scan stopped when an archive could not support five post-transition observations. "
        "The selector was updated to expose right-censoring, tested, then resumed using the completed "
        "scan cache. This collection limitation was not an evaluation failure.","",
        "Files: states.csv, candidates.csv, comparison.csv, summary.json, selection.json, audit.json, "
        "plots/cohort-informativeness.png, scan/ (privileged timing evidence), collected/ (new states), "
        "smoke/ and evaluation/ (raw candidate traces, manifests and reports). "
        "Exact commands are stored in *-command.json and reproduced in STATE_TIMING.md. "
        "All generated output stays Git-ignored."]

    lines+=["","## Per-state outcomes","",
        "| Cohort / state | Seconds | Final count: number of candidates | Selected / best count | Task regret | Initial-member loss |",
        "|---|---:|---|---|---:|---:|"]
    from collections import Counter
    for row in state_rows:
        candidates=[c for c in candidate_rows if c["cohort"]==row["cohort"]
                    and c["id"]==row["id"] and c["seconds"]==row["seconds"]]
        distribution=", ".join(f"{k}: {v}" for k,v in sorted(Counter(c["final_count"] for c in candidates).items()))
        lines.append(f'| {row["cohort"]} / {row["id"]} | {row["seconds"]:g} | {distribution} | '
                     f'{row["selected_count"]} / {row["oracle_count"]} | {row["regret"]} | '
                     f'{row["initial_member_loss_fraction"]:.1%} |')


    new_groups=[g for g in comparison if g["cohort"]=="pre_release"]
    early_groups=[g for g in comparison if g["cohort"]=="early"]
    new8=[g for g in new_groups if g["seconds"]==8][0]
    new24=[g for g in new_groups if g["seconds"]==24][0]
    lines[2:2]=[
        f"**Selected practical window: {selected:g} seconds.**" if selected is not None
        else "**No window met the practical criterion.**",
        "This choice concerns task evaluation only; world-model prediction remains eight seconds.",""]
    transitions=[]
    for row in state_rows:
        if row["cohort"]!="pre_release" or row["seconds"]==8:continue
        prior={c["candidate"]:c for c in candidate_rows if c["cohort"]=="pre_release"
               and c["id"]==row["id"] and c["seconds"]==8}
        current=[c for c in candidate_rows if c["cohort"]=="pre_release"
                 and c["id"]==row["id"] and c["seconds"]==row["seconds"]]
        transitions.append(dict(state=row["id"],seconds=row["seconds"],
            better_than_8s=sum(c["final_count"]>prior[c["candidate"]]["final_count"] for c in current),
            worse_than_8s=sum(c["final_count"]<prior[c["candidate"]]["final_count"] for c in current)))
    write_json(out/"window_transitions.json",transitions)
    interpretation=["","## Interpretation","",
        "Compare progress and loss fractions separately from discrimination. These are selected states, "
        "with repeated scenes and extensive ties. A longer window can expose delayed losses without "
        "finding additional placements. No causal claim or closed-loop success rate follows from this comparison."]
    index=lines.index("## Validation and protocol")
    lines[index:index]=interpretation+[""]

    (out/"report.md").write_text("\n".join(lines)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for cohort,label in [("early","Early (reused)"),("pre_release","Pre-release")]:
        groups=[g for g in comparison if g["cohort"]==cohort]
        for ax,key in zip(axes,["informative_fraction","improving_states"]):
            ax.plot([g["seconds"] for g in groups],[g[key]/(4 if key=="improving_states" else 1) for g in groups],
                    marker="o",label=label)
    axes[0].axhline(.5,color="gray",linestyle="--",label="50% heuristic")
    for ax,title in zip(axes,["States with distinct candidate outcomes","States with any improving candidate"]):
        ax.set(title=title,xlabel="Total evaluation seconds",ylim=(-.03,1.03),xticks=[8,16,24]);ax.legend(fontsize=8)
    axes[0].set_ylabel("Fraction of states")
    fig.tight_layout();(out/"plots").mkdir(exist_ok=True)
    fig.savefig(out/"plots/cohort-informativeness.png",dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"results/state_timing")
    parser.add_argument("--early",type=Path,default=Path(__file__).resolve().parents[1]/"results/extended_pilot/sensitivity")
    parser.add_argument('--source',type=Path,help='Read completed state-timing run here and write reports to --out')
    args=parser.parse_args()
    if args.source and args.out.resolve()==args.source.resolve():parser.error('Use a distinct output directory')
    build(args.out.resolve(),args.early.resolve(),args.source.resolve() if args.source else None)
if __name__=="__main__":main()
