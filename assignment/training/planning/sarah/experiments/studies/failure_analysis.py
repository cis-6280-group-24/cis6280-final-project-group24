"""Read saved arrays only: no model, policy or simulator imports."""
from pathlib import Path
import argparse,json,csv,hashlib,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    start=time.perf_counter();b=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=b/'results')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();root=args.results_root.resolve();out=args.out.resolve()
    sid="s100038-r0-t00630-timing"
    if out.exists():raise RuntimeError("Refusing overwrite")
    paths=[root/"state_timing/evaluation/traces"/(sid+".npz"),
           root/"trajectory_scoring/predictions"/(sid+".npz"),
           root/"state_timing/collected/states"/(sid+".npz"),
           root/"state_timing/evaluation/evaluated"/(sid+".json")]
    hashes={str(p):sha(p) for p in paths}
    with np.load(paths[0]) as f:d={k:f[k] for k in f.files}
    with np.load(paths[1]) as f:p={k:f[k] for k in f.files}
    with np.load(paths[2]) as f:s={k:f[k] for k in f.files}
    doc=json.loads(paths[3].read_text());meta=json.loads(str(s["metadata"]))
    assert str(p["state_sha256"])==sha(paths[2])==doc["input_sha256"]
    ids=p["candidate_ids"].tolist();assert ids==doc["source_candidate_ids"]==list(range(16))
    np.testing.assert_array_equal(p["goal"],s["goal"])
    assert d["actual"].shape==p["predicted"].shape==(16,16,192)
    # Float64 diagnostic arithmetic on saved float32 latents; tolerance-check baseline.
    predicted=p["predicted"].astype(float);actual=d["actual"].astype(float);goal=p["goal"].astype(float)
    pg=((predicted-goal)**2).sum(-1);ag=((actual-goal)**2).sum(-1)
    mse=((predicted-actual)**2).mean(-1)
    np.testing.assert_allclose(pg[:,-1],s["baseline_goal_distances"],rtol=1e-6,atol=1e-6)
    assert int(pg[:,-1].argmin())==int(ag[:,-1].argmin())==meta["baseline_index"]==5
    good=np.flatnonzero(d["counts"][:,-1]==2);assert len(good)==14 and 5 not in good
    actions=np.concatenate([s["raw"].reshape(16,80,25),d["continuation_actions"]],axis=1)
    assert actions.shape==(16,240,25)
    rms=np.sqrt((actions.astype(float)**2).mean(-1))
    delta=np.zeros_like(rms);delta[:,1:]=np.sqrt((np.diff(actions.astype(float),axis=1)**2).mean(-1))
    out.mkdir(parents=True)
    curves=[];physical=[];summary=[]
    for c in ids:
        for k in range(16):
            curves.append(dict(candidate=c,seconds=(k+1)*.5,mse=mse[c,k],
                predicted_goal_distance=pg[c,k],actual_goal_distance=ag[c,k]))
        for t in range(241):
            physical.append(dict(candidate=c,seconds=t/10,count=int(d["counts"][c,t]),
                retained=int(d["retained"][c,t]),height_m=d["heights"][c,t],
                preceding_action_rms=rms[c,t-1] if t else "",
                preceding_action_change_rms=delta[c,t-1] if t else ""))
        summary.append(dict(candidate=c,retains_two_at_24s=bool(c in good),
            mean_mse=float(mse[c].mean()),final_mse=float(mse[c,-1]),
            predicted_terminal=float(pg[c,-1]),actual_terminal=float(ag[c,-1]),
            predicted_mean=float(pg[c].mean()),actual_mean=float(ag[c].mean()),
            final_count=int(d["counts"][c,-1])))
    table(out/"latent_curves.csv",curves);table(out/"physical_action_timeline.csv",physical)
    table(out/"candidate_summary.csv",summary)
    events=[]
    for c in [5,14]:
        for t in np.flatnonzero(np.diff(d["counts"][c]))+1:
            events.append(dict(candidate=c,step=int(t),seconds=t/10,count=int(d["counts"][c,t]),
                retained=int(d["retained"][c,t]),height_m=float(d["heights"][c,t])))
    windows=[]
    for lo,hi in [(8,16),(16,20),(20,21.2),(21.2,21.3),(21.3,24)]:
        a,z=round(lo*10),round(hi*10)
        windows.append(dict(start=lo,end=hi,candidate5_action_rms=float(rms[5,a:z].mean()),
            good_action_rms_min=float(rms[good,a:z].mean(1).min()),
            good_action_rms_max=float(rms[good,a:z].mean(1).max()),
            candidate5_action_change=float(delta[5,a:z].mean()),
            good_change_min=float(delta[good,a:z].mean(1).min()),
            good_change_max=float(delta[good,a:z].mean(1).max()),
            candidate5_height_min=float(d["heights"][5,a:z+1].min()),
            candidate5_height_max=float(d["heights"][5,a:z+1].max())))
    table(out/"action_windows.csv",windows)
    evidence=dict(state=sid,retaining_candidates=good.tolist(),events=events,action_windows=windows,
        candidate5=summary[5],retaining_mean_mse_range=[float(mse[good].mean(1).min()),float(mse[good].mean(1).max())],
        candidate5_initial_member_retention_values=np.unique(d["retained"][5]).tolist(),
        inputs=hashes,runtime_seconds=time.perf_counter()-start)
    (out/"evidence.json").write_text(json.dumps(evidence,indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4));t=np.arange(1,17)/2
    for ax,values,title in zip(axs,[mse,pg,ag],["Latent MSE","Predicted goal distance","Actual goal distance"]):
        for c in good:ax.plot(t,values[c],color="gray",alpha=.3)
        ax.plot(t,values[good].mean(0),color="blue",label="14 retaining: mean")
        ax.plot(t,values[5],color="red",label="Candidate 5")
        ax.set(title=title,xlabel="Seconds",ylabel="MSE" if title=="Latent MSE" else "Squared L2")
    axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/"latent-goal-trajectories.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(4,1,figsize=(10,10),sharex=True)
    for ax,values,title in zip(axs,[d["counts"],d["retained"],d["heights"]],["Connected-tower count","Initial members retained","Tower height (m)"]):
        for c in good:ax.plot(np.arange(241)/10,values[c],color="gray",alpha=.3)
        ax.plot(np.arange(241)/10,values[5],color="red",label="Candidate 5");ax.set_ylabel(title)
    for c in good:axs[3].plot(np.arange(1,241)/10,rms[c],color="gray",alpha=.2)
    axs[3].plot(np.arange(1,241)/10,rms[5],color="red");axs[3].set(ylabel="Normalized action RMS",xlabel="Seconds after saved state")
    for ax in axs:ax.axvline(8,color="blue",ls="--");ax.axvline(21.3,color="black",ls=":")
    axs[0].set_title("Gray: 14 candidates retaining two boxes; blue: policy-only continuation starts")
    fig.tight_layout();fig.savefig(out/"failure-timeline.png",dpi=150);plt.close(fig)
    lost=np.flatnonzero(np.diff(d['counts'][5])<0)+1
    lines=['# Offline failure timeline','',f'State: {sid}; retaining comparison candidates: {good.tolist()}.',
           f'Candidate 5 count-loss samples (seconds): {(lost/10).tolist()}.',
           f'Candidate 5 mean latent MSE: {mse[5].mean():.6f}; retaining range: '
           f'{mse[good].mean(1).min():.6f}-{mse[good].mean(1).max():.6f}.',
           f'Predicted / actual terminal goal distances: {pg[5,-1]:.6f} / {ag[5,-1]:.6f}.',
           '','See latent-goal-trajectories.png, failure-timeline.png, latent_curves.csv, '
           'physical_action_timeline.csv and action_windows.csv for temporal evidence.',
           'Count and retention are support/contact-derived metrics, not proof of physical collapse. '
           'No post-eight-second RGB or object contact histories exist in this input. '
           'This offline report cannot establish a physical cause. See the separate paired-continuation study for added physical logging.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    assert all(sha(Path(path))==v for path,v in hashes.items())
    print(json.dumps(evidence,indent=2))
if __name__=="__main__":main()
