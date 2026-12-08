"""Approved inference recovery followed by offline scoring; no simulator or sampling."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from assignment.training.planning.sarah.experiments.core.io import load_state,digest,write_json,write_npz
from assignment.training.planning.sarah.experiments.studies.extended import validate_source
from assignment.training.planning.sarah.experiments.studies.extended_jobs import continuation_agent
from assignment.training.planning.sarah.experiments.core.inference import predict,goal_distances,raw_actions
from assignment.training.planning.sarah.experiments.core.report import csv_table

def main():
    started=time.perf_counter();torch.set_num_threads(1)
    base=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=base/'results')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--recover-predictions',action='store_true',help='Explicitly allow four world-model inference batches; no simulation')
    args=parser.parse_args();root=args.results_root.resolve();out=args.out.resolve()
    if out.exists():raise RuntimeError("Use a fresh output directory; refusing to overwrite")
    out.mkdir(parents=True)
    checks=[];inputs={};items=[]
    try:
        for cohort,source,evaluation in [
            ("early",root/"pilot",root/"extended_pilot/sensitivity"),
            ("pre_release",root/"state_timing/collected",root/"state_timing/evaluation")]:
            config=json.loads((source/'manifest.json').read_text())['config']
            agent=None
            if args.recover_predictions:
                config=validate_source(source);agent=continuation_agent(config)
            for path in sorted((evaluation/"evaluated").glob("*.json")):
                doc=json.loads(path.read_text());sid=path.stem
                statepath=source/"states"/(sid+".npz")
                record,meta=load_state(statepath)
                assert digest(statepath)==doc["input_sha256"]
                assert meta["world_model"]["sha256"]==config["world_model"]["sha256"] and meta["policy"]["sha256"]==config["policy"]["sha256"]
                assert record["chunks"].shape==(16,16,125)
                np.testing.assert_array_equal(raw_actions(record["chunks"],record["action_mean"],record["action_std"]),record["raw"])
                inputs[str(path)]=digest(path);inputs[str(statepath)]=digest(statepath)
                if cohort=="early":
                    predpath=source/"traces"/(sid+".npz");inputs[str(predpath)]=digest(predpath)
                    with np.load(predpath) as f:prediction=f["predicted"]
                elif args.recover_predictions:
                    prediction=predict(agent,record["context"],record["past"],record["chunks"])
                else:
                    predpath=root/'trajectory_scoring/predictions'/(sid+'.npz')
                    inputs[str(predpath)]=digest(predpath)
                    with np.load(predpath,allow_pickle=False) as saved:
                        assert saved['candidate_ids'].tolist()==list(range(16))
                        assert str(saved['state_sha256'])==digest(statepath)
                        np.testing.assert_array_equal(saved['goal'],record['goal'])
                        prediction=saved['predicted']
                assert prediction.shape==(16,16,192) and np.isfinite(prediction).all()
                device=agent.device if agent is not None else 'cpu'
                z=torch.as_tensor(prediction,device=device)
                goal=torch.as_tensor(record['goal'],device=device)
                distances=(z-goal).square().sum(-1)
                terminal=distances[:,-1].cpu().numpy()
                error=float(np.max(np.abs(terminal-record["baseline_goal_distances"])))
                np.testing.assert_allclose(terminal,record["baseline_goal_distances"],rtol=1e-5,atol=1e-6)
                assert int(terminal.argmin())==meta["baseline_index"]
                np.testing.assert_array_equal(distances[:,-1].cpu().numpy(),terminal)
                mean=distances.mean(-1).cpu().numpy()
                checks.append(dict(state=sid,terminal_max_abs_error=error,baseline_index=meta["baseline_index"]))
                if cohort=="pre_release":
                    write_npz(out/"predictions"/(sid+".npz"),dict(predicted=prediction,goal=record["goal"],
                        candidate_ids=np.arange(16),state_sha256=np.array(digest(statepath))))
                ids=doc["source_candidate_ids"];assert ids==list(range(16))
                outcomes={}
                for row in doc["candidates"]:
                    key=(int(row["source_candidate"]),float(row["seconds"]))
                    assert key not in outcomes
                    assert ids[int(row["candidate"])]==key[0]
                    assert abs(row["predicted_goal_distance_8s"]-float(terminal[key[0]]))<1e-4
                    outcomes[key]=row
                assert len(outcomes)==48
                items.append((cohort,sid,meta,terminal,mean,outcomes))
        assert len(items)==8
    except Exception as exc:
        write_json(out/"validation_failure.json",dict(error=repr(exc),completed_checks=checks))
        raise
    write_json(out/"validation.json",dict(checks=checks,inputs=inputs,inference_batches=4 if args.recover_predictions else 0,
        model=config["world_model"],policy=config["policy"],rtol=1e-5,atol=1e-6))
    rows=[];candidates=[]
    for cohort,sid,meta,terminal,mean,obs in items:
        baseline=meta["baseline_index"]
        for c in range(16):
            for w in [8,16,24]:
                o=obs[c,w]
                candidates.append(dict(state=sid,cohort=cohort,candidate_id=c,seconds=w,
                    terminal_distance=float(terminal[c]),mean_trajectory_distance=float(mean[c]),
                    initial_count=meta["initial_count"],final_count=o["final_count"],
                    initial_members_retained=o["initial_members_retained"],
                    retains_initial_count=o["final_count"]>=meta["initial_count"],
                    retains_8s_count=o["final_count"]>=obs[c,8]["final_count"]))
        for alpha in [0.,.25,.5,.75,1.]:
            scores=alpha*terminal+(1-alpha)*mean
            selected=int(scores.argmin());ties=np.flatnonzero(scores==scores.min()).tolist()
            if alpha==1:assert selected==baseline
            for w in [8,16,24]:
                actual=obs[selected,w]["final_count"];bc=obs[baseline,w]["final_count"]
                counts=[obs[c,w]["final_count"] for c in range(16)]
                rows.append(dict(state=sid,cohort=cohort,alpha=alpha,seconds=w,
                    baseline_candidate=baseline,selected_candidate=selected,score=float(scores[selected]),
                    score_ties=ties,selection_changed=selected!=baseline,
                    terminal_distance=float(terminal[selected]),mean_trajectory_distance=float(mean[selected]),
                    actual_count=actual,baseline_count=bc,task_regret=max(counts)-actual,
                    baseline_regret=max(counts)-bc,task_delta=actual-bc,
                    comparison="improve" if actual>bc else "worsen" if actual<bc else "tie",
                    distinct_outcomes=len(set(counts)),informative=len(set(counts))>1,
                    initial_members_retained=obs[selected,w]["initial_members_retained"],
                    retains_initial_count=actual>=meta["initial_count"],
                    retains_8s_count=actual>=obs[selected,8]["final_count"]))
    summary=[]
    for alpha in [0.,.25,.5,.75,1.]:
        for w in [8,16,24]:
            g=[r for r in rows if r["alpha"]==alpha and r["seconds"]==w]
            summary.append(dict(alpha=alpha,seconds=w,states=len(g),
                informative_states=sum(r["informative"] for r in g),
                changed_selections=sum(r["selection_changed"] for r in g),
                improved=sum(r["comparison"]=="improve" for r in g),
                worsened=sum(r["comparison"]=="worsen" for r in g),
                tied=sum(r["comparison"]=="tie" for r in g),
                mean_regret=float(np.mean([r["task_regret"] for r in g]))))
    csv_table(out/"selections.csv",rows);csv_table(out/"candidates.csv",candidates)
    csv_table(out/"summary.csv",summary)
    csv_table(out/"informative_selections.csv",[r for r in rows if r["informative"]])
    write_json(out/"summary.json",summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for w in [16,24]:
        g=[r for r in summary if r["seconds"]==w]
        ax.plot([r["alpha"] for r in g],[r["mean_regret"] for r in g],marker="o",
                label=f'{w}s: {g[0]["informative_states"]}/8 informative states')
    ax.set(xlabel="Alpha (1 = terminal-only baseline)",ylabel="Mean task regret (boxes)",
        title="Offline rescoring: 8 selected states; task ties common",xticks=[0,.25,.5,.75,1])
    ax.legend();fig.tight_layout();fig.savefig(out/"regret-by-alpha.png",dpi=160);plt.close(fig)
    lines=["# Offline trajectory scoring","",
        f"States: {len(items)}. Inference batches: {4 if args.recover_predictions else 0}. "
        "No new candidates or simulator trajectories. Prediction horizon: eight seconds; task labels: 8/16/24s.",
        "Squared L2 distance uses original unnormalized latents and goals. Float32 reduction uses CPU "
        "for saved-array analysis; terminal scores must match saved baseline scores within rtol=1e-5, atol=1e-6 "
        "and reproduce the selected baseline candidate. Candidate joins use explicit IDs and input hashes.",
        "",
        "| Alpha | Seconds | Changed selections | Improved | Worsened | Tied | Informative states | Mean regret |",
        "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f'| {r["alpha"]} | {r["seconds"]} | {r["changed_selections"]} | {r["improved"]} | '
                     f'{r["worsened"]} | {r["tied"]} | {r["informative_states"]}/{r["states"]} | {r["mean_regret"]:.4f} |')
    lines += ["","## Previously failing state","",
              "| Alpha | Candidate | Predicted terminal | Predicted mean | Counts 8/16/24 | Regrets 8/16/24 |",
              "|---|---|---|---|---|---|"]
    for alpha in [0.,.25,.5,.75,1.]:
        g=[r for r in rows if r["state"]=="s100038-r0-t00630-timing" and r["alpha"]==alpha]
        if g:
            r=g[0]
            lines.append(f'| {alpha} | {r["selected_candidate"]} | {r["terminal_distance"]:.6f} | '
                         f'{r["mean_trajectory_distance"]:.6f} | {[v["actual_count"] for v in g]} | '
                         f'{[v["task_regret"] for v in g]} |')
    best24=[r for r in summary if r["seconds"]==24]
    baseline24=next(r for r in best24 if r["alpha"]==1)
    improved=any(r["mean_regret"]<baseline24["mean_regret"] for r in best24)
    lines += ["","Recommendation: "+("A descriptive gain warrants controlled closed-loop validation before deployment."
        if improved else "Retain the baseline: no mean task-regret gain at 24s in this sample."),
        "Small retrospectively selected sample; repeated scenes and outcome ties limit inference. "
        "Offline selection is not a deployed closed-loop success rate.",
        "See selections.csv, informative_selections.csv and candidates.csv for state-level evidence and retention."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    write_json(out/"runtime.json",dict(elapsed_seconds=time.perf_counter()-started))
    for path,sha in inputs.items():assert digest(path)==sha
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
