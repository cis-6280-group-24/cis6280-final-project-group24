"""Small nested-window task evaluation; no training or planner modifications."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from assignment.training.planning.sarah.experiments.studies.extended_jobs import extended_job
from assignment.training.planning.sarah.experiments.core.extended_metrics import aggregate,select_window
from assignment.training.planning.sarah.experiments.core.io import ROOT,digest,identity,provenance,write_json
from assignment.training.planning.sarah.experiments.core.report import csv_table
from assignment.training.planning.sarah.experiments.core.workers import map_jobs

DEFAULT_STATES=("s100035-r0-t00250","s100057-r0-t00255","s100038-r0-t00645","s100035-r2-t01110")


def validate_source(source):
    manifest=json.loads((source/"manifest.json").read_text())
    config=manifest["config"]
    from ..core.io import local_artifact
    # Identity hashes stay unchanged; only local runtime paths are resolved.
    import copy
    config=copy.deepcopy(config)
    for key in ('policy','world_model','goals'):
        config[key]['path']=str(local_artifact(config[key]['path']))
    if config.get("software_fixture"):
        raise ValueError("This follow-up requires the pretrained artifacts")
    for key in ("policy","world_model","goals"):
        if identity(config[key]["path"])!=config[key]:
            raise ValueError(f"Changed {key} artifact")
    current=provenance()
    if current["versions"]!=manifest["provenance"]["versions"]:
        raise ValueError("Core package versions changed since source collection")
    # Extension code may change; physics, baseline inference and assets may not.
    for name,old in manifest["provenance"]["source_hashes"].items():
        if "/planning/sarah/experiments/" in name:
            continue
        if digest(ROOT/name)!=old:
            raise ValueError(f"Source dependency changed since collection: {name}")
    return config


def report(out):
    docs=[json.loads(p.read_text()) for p in sorted((out/"evaluated").glob("*.json"))
          if not (out/"failures"/p.name).exists()]
    states=[r for d in docs for r in d["states"]]
    candidates=[r for d in docs for r in d["candidates"]]
    csv_table(out/"states.csv",states)
    csv_table(out/"candidates.csv",candidates)
    groups=aggregate(states)
    chosen=select_window(groups)
    failed=[p.name for p in (out/"failures").glob("*.json")]
    summary=dict(states=len(docs),candidate_trajectories=sum(len(d["source_candidate_ids"]) for d in docs),
                 windows=groups,selected_window_seconds=chosen,criterion="at least half of states have >=2 final counts",
                 failures=failed)
    write_json(out/"summary.json",summary)
    lines=["# Extended task-window diagnostic","",
           "Original candidates and world-model predictions span eight seconds. After those candidates, "
           "the unchanged pretrained LatentPolicyAgent continues closed-loop, sampling one chunk and "
           "executing its first block every 0.5 seconds. Outcomes measure this standardized continuation, "
           "not globally optimal long-term actions.","",
           f"Completed {len(docs)} states and {summary['candidate_trajectories']} candidate trajectories. "
           f"Failures: {len(failed)}.","",
           "| Total seconds | States | Distinguishable states | Improving candidates | Decreasing candidates | "
           "Oracle agreement (informative states only) | Mean task regret | Changed pair relations vs 8s |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        agree="undefined" if g["informative_oracle_agreement"] is None else f'{g["informative_oracle_agreement"]:.1%}'
        lines.append(f'| {g["seconds"]:g} | {g["states"]} | {g["informative_fraction"]:.1%} | '
                     f'{g["improving_fraction"]:.1%} | {g["decreasing_fraction"]:.1%} | {agree} | '
                     f'{g["mean_regret"]:.3f} | {g["changed_pair_fraction"]:.1%} |')
    lines += ["",f"Shortest window meeting the practical 50% criterion: **{chosen if chosen is not None else 'none'} seconds**."
              if chosen is not None else "No tested window met the practical 50% discrimination criterion.",
              "This is a practical selection heuristic, not a statistical significance threshold.",
              "",
              "All-tied states are explicitly uninformative. Their raw tie-aware oracle agreement can be 100%, "
              "but they are excluded from the informative-only agreement column. Increasing/decreasing "
              "fractions compare final current count with the initial count. Peak count, transient loss, "
              "height and member retention are separate CSV fields.",
              "",
              "Pair-relation changes include ties becoming ordered; strict reversals among previously and "
              "currently ordered pairs are recorded separately. Predicted-score/task-rank correlations are "
              "undefined when task outcomes are constant. Eight-second prediction MSE and goal-oracle "
              "measurements remain attached to every state and are not recomputed at longer model horizons.",
              "",
              "Each candidate is simulated once to the longest requested window, and all shorter measurements "
              "are prefixes of that same run. Continuation receives actual image history and the same "
              "per-state seed for every candidate. No task metrics or oracle results enter the controller.",
              "",
              "Samples are small and selected, with repeated scenes and rare taller states. Descriptive "
              "percentages do not establish causation. State timing and stochastic continuation can matter "
              "as much as window length. See the final run summary for the timing comparison and stopping decision.",
              "",
              "Runtime per state is in evaluated/*.json. Cumulative per-window candidate simulation times "
              "are in states.csv; they are nested times and must not be added together. Full command wall time "
              "is recorded in runtime.json. No videos or checkpoints are generated."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if states:
        plots(out,states,groups)
    return summary


def plots(out,states,groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=out/"plots";folder.mkdir(exist_ok=True)
    windows=[g["seconds"] for g in groups]
    fig,ax=plt.subplots()
    ax.plot(windows,[g["informative_fraction"] for g in groups],marker="o")
    ax.axhline(.5,color="gray",linestyle="--",label="50% heuristic")
    ax.set(xlabel="Total simulation window (seconds)",ylabel="Fraction of states with distinct outcomes",
           ylim=(-.05,1.05),xticks=windows)
    ax.legend();fig.tight_layout();fig.savefig(folder/"window-discrimination.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for sid in sorted({r["id"] for r in states}):
        rows=sorted([r for r in states if r["id"]==sid],key=lambda r:r["seconds"])
        axes[0].plot([r["seconds"] for r in rows],[r["distinct_outcomes"] for r in rows],marker="o",label=sid)
        axes[1].plot([r["seconds"] for r in rows],[r["regret"] for r in rows],marker="o")
    axes[0].set(ylabel="Distinct final box counts",xlabel="Total seconds",xticks=windows)
    axes[1].set(ylabel="Selected-candidate task regret (boxes)",xlabel="Total seconds",xticks=windows)
    axes[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(folder/"state-outcomes-and-regret.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1]/"results/pilot")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--states",nargs="+",default=list(DEFAULT_STATES))
    parser.add_argument("--windows",nargs="+",type=float,default=[8,16,24])
    parser.add_argument("--seed",type=int,default=20261112)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--gpus",default="0")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--verify-order",action="store_true")
    parser.add_argument("--allow-32",action="store_true")
    parser.add_argument("--report-only",action="store_true")
    args=parser.parse_args()
    out=args.out.resolve();source=args.source.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        print(json.dumps(report(out)));return
    if args.smoke:
        args.states=args.states[:1];args.windows=[8,8.5];args.verify_order=True;args.workers=1
    if not 1<=len(set(args.states))<=5 or len(args.states)!=len(set(args.states)):
        parser.error("Use 1..5 unique states; this is a small focused diagnostic")
    windows=sorted(set(args.windows))
    if min(windows)!=8 or max(windows)>32 or any(w*2!=int(w*2) for w in windows):
        parser.error("Windows must include 8 s and use half-second boundaries up to 32 s")
    if max(windows)>24 and not args.allow_32:
        parser.error("32 s requires explicit --allow-32 after shorter windows were inconclusive")
    if args.workers<1:parser.error("workers must be positive")
    config=validate_source(source)
    paths=[source/"states"/(sid+".npz") for sid in args.states]
    for path in paths:
        if not path.is_file():parser.error(f"Missing state: {path}")
    manifest=dict(schema="extended-task-v1",source=str(source),inputs={p.name:digest(p) for p in paths},
                  windows=windows,seed=args.seed,smoke=args.smoke,verify_order=args.verify_order,
                  config=config,continuation=dict(kind="LatentPolicyAgent",generate=16,execute=1,n_steps=10,lag=0),
                  provenance=provenance())
    target=out/"manifest.json"
    if target.exists() and json.loads(target.read_text())!=manifest:
        parser.error("Existing output has different inputs/configuration/code; use a new output directory")
    write_json(target,manifest)
    started=time.perf_counter()
    jobs=[(str(source),config,str(p),str(out),windows,args.seed,args.smoke,args.verify_order) for p in paths]
    results=map_jobs(extended_job,jobs,args.workers,[int(g) for g in args.gpus.split(",")],config["device"])
    summary=report(out)
    elapsed=time.perf_counter()-started
    write_json(out/"runtime.json",dict(elapsed_seconds=elapsed,workers=args.workers,complete=all(results),
                                     states=len(results),candidate_trajectories=summary["candidate_trajectories"]))
    print(json.dumps(dict(**summary,elapsed_seconds=elapsed)),flush=True)
    if not all(results):raise SystemExit("Evaluation failed; inspect failures/*.json")


if __name__=="__main__":
    main()
