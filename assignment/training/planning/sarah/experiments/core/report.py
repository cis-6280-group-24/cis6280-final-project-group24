"""Scene-clustered summaries and six standalone PNG diagnostics."""
import csv
import json
from pathlib import Path
import numpy as np
from assignment.training.planning.sarah.experiments.core.io import write_json
from assignment.training.planning.sarah.experiments.core.metrics import scene_summary

MEASURES = ("mean_mse","final_mse","goal_agreement","task_agreement","goal_regret",
            "task_regret","improving_fraction","any_improvement","ranking_correlation",
            "goal_oracles_share_task_best","selected_task_count","oracle_task_count",
            "goal_selected_task_count","model_goal_oracle_overlap","model_task_oracle_overlap")


def csv_table(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})


def report(out):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    docs = [json.loads(p.read_text()) for p in sorted((out/"evaluated").glob("*.json"))]
    docs = [d for d in docs if not (out/"failures"/(d["state"]["id"]+".json")).exists()]
    states = [d["state"] for d in docs]
    candidates = [c for d in docs for c in d["candidates"]]
    csv_table(out/"states.csv", states)
    csv_table(out/"candidates.csv", candidates)
    summaries = {}
    for h in sorted({r["horizon_blocks"] for r in states}):
        for height in sorted({r["initial_count"] for r in states if r["horizon_blocks"]==h}):
            rows = [r for r in states if r["horizon_blocks"]==h and r["initial_count"]==height]
            summaries[f"h{h}-stack{height}"] = dict(
                horizon_blocks=h, initial_count=height, states=len(rows),
                metrics={key:scene_summary(rows,key) for key in MEASURES})
    collected = list((out/"states").glob("*.npz"))
    evaluated_ids = {r["id"] for r in states}
    pending = [p.stem for p in collected if p.stem not in evaluated_ids]
    failed = [sid for sid in pending if (out/"failures"/f"{sid}.json").exists()]
    write_json(out/"summary.json", dict(groups=summaries, collected=len(collected),
                                      evaluated=len(states), pending=pending, failed=failed))
    plots(out, docs)
    manifest = json.loads((out/"manifest.json").read_text()) if (out/"manifest.json").exists() else {}
    fixture = manifest.get("config", {}).get("software_fixture", False)
    lines = [
        "# Frozen-model stacking diagnostics",
        "\n**UNTRAINED RANDOM FIXTURE: software test only; no scientific conclusions.**" if fixture else "",
        "",
        f"Collected {len(collected)} states; evaluated {len(states)}; pending {len(pending)} "
        f"(including {len(failed)} failures). Failed states are excluded, never assigned zero error.",
        "",
        "These are fixed-horizon, open-loop candidate diagnostics, not a closed-loop success benchmark. "
        "Oracles see only the sampled candidate set. They never control the baseline.",
        "",
        "## Coverage and uncertainty",
        "",
        "Each table entry averages states and policy seeds within a scene, then gives each scene equal "
        "weight. The 95% percentile interval resamples whole scenes (1,000 bootstrap draws, seed 0). "
        "One-scene intervals are undefined. Intervals are descriptive and can be unreliable for few scenes.",
        "",
        "| Future blocks | Initial boxes | States | Scenes | Final MSE | Goal agreement | Task agreement | "
        "Goal regret | Task regret | Improving fraction |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    def fmt(m):
        if m["mean"] is None:
            return "undefined"
        value=f'{m["mean"]:.4g}'
        if m["ci95"] is not None:
            value += f' [{m["ci95"][0]:.3g}, {m["ci95"][1]:.3g}]'
        return value
    for group in summaries.values():
        m=group["metrics"]
        entries=[str(group["horizon_blocks"]),str(group["initial_count"]),str(group["states"]),
                 str(m["final_mse"]["scenes"])]
        entries += [fmt(m[k]) for k in ("final_mse","goal_agreement","task_agreement",
                                       "goal_regret","task_regret","improving_fraction")]
        lines.append("| "+" | ".join(entries)+" |")
    observed=sorted({r["initial_count"] for r in states})
    lines += ["",f"Observed categories: {observed}. Missing categories are not inferred.",
              "", "## What the measurements mean", "",
              "- Prediction MSE averages latent features; final MSE uses only the last future block. "
              "The horizon curve uses the observation after each five-action block.",
              "- Goal distances use the baseline squared L2 sum to the active subgoal. Goal regret is "
              "actual distance of the model choice minus the smallest actual distance.",
              "- Task oracle maximizes final connected-tower count. Task regret is the best final "
              "count minus the model choice's final count. Peak count, height in meters, and loss of "
              "initial members are recorded separately.",
              "- Agreement accepts any tied oracle optimum (atol=1e-6, rtol=1e-5); indices retain "
              "first-index argmin/argmax for audit. Model tie sets and optimum-set overlaps are also "
              "saved: selected-action disagreement inside a predicted tie is not a strict ranking reversal. "
              "Spearman correlation uses average ranks; constant "
              "rankings are undefined. Task ties can be common.",
              "- Improving fraction counts candidates whose final tower count exceeds the initial "
              "count. It measures availability within this sample, not intrinsic policy capability.",
              "- Count loss is any drop below the initial current count. It can include deliberate "
              "unstacking or transient contact and is not a validated collapse label. Counts and "
              "heights are instantaneous simulator support metrics, not terminal stability scores.",
              "", "## Evidence for the three hypotheses", ""]
    for h in sorted({r["horizon_blocks"] for r in states}):
        base=summaries.get(f"h{h}-stack0")
        taller=[g for g in summaries.values() if g["horizon_blocks"]==h and g["initial_count"]>0]
        if not base or not taller:
            lines.append(f"- Horizon {h}: insufficient observed height categories to compare H1/H2/H3.")
            continue
        for group in taller:
            m,b=group["metrics"],base["metrics"]
            delta=lambda key:m[key]["mean"]-b[key]["mean"]
            lines.append(
                f'- {h} blocks, height {group["initial_count"]} versus 0: final MSE difference '
                f'{delta("final_mse"):+.4g}, goal agreement difference {delta("goal_agreement"):+.3g} '
                f'(H1); improving-fraction difference {delta("improving_fraction"):+.3g} (H2). '
                f'At height {group["initial_count"]}, the goal and task oracle sets overlap in '
                f'{m["goal_oracles_share_task_best"]["mean"]:.3g} of states (H3 diagnostic).')
    lines += [
        "",
        "H1 is supported by higher prediction error together with worse goal ranking/agreement at "
        "matched horizons; stable or decreasing errors weigh against it. H2 is supported by fewer "
        "improving candidates and low best-available task outcomes; plentiful useful candidates weigh "
        "against candidate scarcity. H3 is supported by good predicted/actual goal agreement together "
        "with poor physical outcomes and disjoint goal/task oracle sets; overlap and good physical "
        "outcomes weigh against it. These patterns can coexist and do not identify a primary cause.",
        "",
        "Selection favors the first qualifying states spaced by the collection interval, with a quota "
        "per scene/seed/height. Rare tall states therefore come from successful survivor scenes. "
        "Height, scene difficulty, subgoal, and episode time can be confounded. Inspect scene IDs, "
        "step, goal index, tie sets and within-scene comparisons before causal claims. Bootstrap "
        "intervals describe variability, not those biases.",
        "",
        "A short horizon may offer no opportunity to complete a placement. Compare heights only at "
        "identical horizons and candidate budgets; inspect the per-step curve separately. The baseline "
        "predicts un-clipped normalized proposals, while the simulator executes clipped raw actions. "
        "This preserves baseline behavior, but saturation contributes to prediction error.",
        "",
        "## Artifacts", "",
        "states.csv and candidates.csv are the flat audit tables; summary.json contains intervals and "
        "coverage. states/*.npz contain replay and model inputs; traces/*.npz contain candidate latent "
        "and physical trajectories. See SCHEMA.md in the source folder for shapes and definitions.",
    ]
    (out/"report.md").write_text("\n".join(lines)+"\n")


def plots(out, docs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures=out/"plots"
    figures.mkdir(exist_ok=True)
    if not docs:
        return
    states=[d["state"] for d in docs]
    manifest=json.loads((out/"manifest.json").read_text()) if (out/"manifest.json").exists() else {}
    fixture=manifest.get("config",{}).get("software_fixture",False)
    for horizon in sorted({s["horizon_blocks"] for s in states}):
        rows=[s for s in states if s["horizon_blocks"]==horizon]
        levels=sorted({s["initial_count"] for s in rows})
        groups=[[s for s in rows if s["initial_count"]==k] for k in levels]
        def save(fig,name):
            if fixture:
                fig.suptitle("UNTRAINED RANDOM FIXTURE: SOFTWARE TEST ONLY",fontsize=9)
            fig.tight_layout()
            fig.savefig(figures/f"h{horizon}-{name}.png",dpi=160)
            plt.close(fig)
        fig,ax=plt.subplots()
        ax.boxplot([[s["final_mse"] for s in g] for g in groups],tick_labels=levels)
        ax.set(xlabel="Initial current tower count",ylabel="Final latent MSE",
               title=f"Prediction error ({horizon} future blocks; per state)")
        save(fig,"prediction-by-height")
        fig,ax=plt.subplots()
        for k,g in zip(levels,groups):
            values=[]
            for step in range(horizon):
                values.append(scene_summary([dict(scene=s["scene"],value=s["mse_by_step"][step])
                                              for s in g],"value")["mean"])
            ax.plot(np.arange(1,horizon+1),values,marker=".",label=f"{k} boxes")
        ax.legend()
        ax.set(xlabel="Future block (5 control steps / 0.5 s)",ylabel="Scene-weighted latent MSE")
        save(fig,"prediction-by-horizon")
        fig,ax=plt.subplots()
        for key,label in [("goal_agreement","Goal oracle"),("task_agreement","Task oracle")]:
            means=[scene_summary(g,key)["mean"] for g in groups]
            ax.plot(levels,means,marker="o",label=label)
        ax.set(xlabel="Initial current tower count",ylabel="Tie-aware agreement",ylim=(-.05,1.05))
        ax.legend()
        save(fig,"oracle-agreement")
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,key,label in zip(axes,["goal_regret","task_regret"],["Squared latent distance","Box count"]):
            summaries=[scene_summary(g,key) for g in groups]
            means=np.array([m["mean"] for m in summaries])
            ax.plot(levels,means,marker="o")
            for level,m in zip(levels,summaries):
                if m["ci95"]:
                    ax.vlines(level,*m["ci95"])
            ax.set(xlabel="Initial current tower count",ylabel=f"Oracle regret ({label})")
        save(fig,"oracle-regret")
        fig,ax=plt.subplots()
        ax.boxplot([[s["improving_fraction"] for s in g] for g in groups],tick_labels=levels)
        ax.set(xlabel="Initial current tower count",ylabel="Fraction of candidates improving final count",
               ylim=(-.05,1.05))
        save(fig,"candidate-quality")
        fig,axes=plt.subplots(1,len(levels),figsize=(4*len(levels),4),squeeze=False)
        for ax,k,g in zip(axes[0],levels,groups):
            representative=sorted(g,key=lambda s:s["final_mse"])[len(g)//2]
            doc=next(d for d in docs if d["state"]["id"]==representative["id"])
            c=doc["candidates"]
            ax.scatter([x["predicted_rank"] for x in c],[x["actual_rank"] for x in c])
            ax.plot([0,len(c)-1],[0,len(c)-1],color="gray",linestyle="--")
            ax.set(xlabel="Predicted rank (0=best)",ylabel="Actual goal-distance rank",
                   title=f'{k} boxes\n{representative["id"]}')
        save(fig,"candidate-ranking")
