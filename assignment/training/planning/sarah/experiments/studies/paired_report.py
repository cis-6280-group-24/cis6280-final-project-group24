"""OFFLINE: report an existing paired-continuation run."""
import argparse,csv,json
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise ValueError("Choose a fresh report output directory")
    summary=json.loads((a.source/"summary.json").read_text())
    arrays={}
    for mode in ("policy_replay","world_model_planner"):
        with np.load(a.source/(mode+".npz"),allow_pickle=False) as f:arrays[mode]={k:f[k] for k in f.files}
    a.out.mkdir(parents=True)
    lines=["# Paired continuation comparison","",
        "Identical original eight-second candidate; saved policy actions versus unchanged world-model planner.",
        "One state and one seed. Count excludes hand-contact objects; count loss alone does not prove falling.","",
        "| Arm | Count 8s | Count 16s | Count 24s | Recorded transitions |",
        "|---|---|---|---|---|"]
    rows=[]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    for mode,d in arrays.items():
        counts=d["count"];changes=np.flatnonzero(np.diff(counts))+1
        transitions=[(float(d["seconds"][i]),int(counts[i])) for i in changes]
        lines.append(f"| {mode} | {counts[0]} | {counts[80]} | {counts[160]} | {transitions} |")
        for i in changes:
            lost=np.flatnonzero(d["members"][i-1]&~d["members"][i])
            for obj in lost:
                support=np.flatnonzero(d["object_support"][i,:,obj]).tolist()
                lines.append(f"\n{mode}: at {d['seconds'][i]:g}s object {obj} leaves counted membership; "
                    f"hand contacts={int(d['object_hand_contacts'][i,obj])}, supporting objects={support}, "
                    f"center z={float(d['object_pose'][i,obj,2]):.6f}m.\n")
        for i,t in enumerate(d["seconds"]):
            rows.append(dict(arm=mode,seconds=float(t),count=int(counts[i]),height=float(d["height"][i]),
                hand_contacts=d["object_hand_contacts"][i].tolist(),members=d["members"][i].tolist()))
        ax.step(d["seconds"],counts,where="post",label=mode)
    ax.set(xlabel="Seconds from original state",ylabel="Connected-tower count",title="Single paired continuation");ax.legend()
    fig.tight_layout();fig.savefig(a.out/"paired-counts.png",dpi=150);plt.close(fig)
    with (a.out/"timeline.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (a.out/"report.md").write_text("\n".join(lines)+"\n")
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2))
if __name__=="__main__":main()
