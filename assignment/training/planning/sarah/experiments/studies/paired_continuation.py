"""One paired endpoint comparison; unchanged baseline planner."""
import argparse,os,json,time,traceback
from pathlib import Path
import numpy as np
from assignment.training.planning.sarah.experiments.core.io import load_state,write_json,write_npz,digest,provenance
from assignment.training.planning.sarah.experiments.studies.extended import validate_source
from assignment.training.planning.sarah.experiments.core.collect import get_agent
from assignment.training.planning.sarah.experiments.core.replay import replay_state,tile,current_tower,integration,Snapshot
from assignment.training.planning.sarah.experiments.studies.timing_states import observe_prefix

def main():
    os.environ["MUJOCO_GL"]="egl";os.environ["PYOPENGL_PLATFORM"]="egl"
    import torch
    torch.set_num_threads(1)
    b=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=b/'results')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();root=args.results_root.resolve();out=args.out.resolve()
    if out.exists():raise RuntimeError("Refusing overwrite")
    out.mkdir(parents=True);started=time.perf_counter();env=None
    try:
        source=root/"state_timing/collected"
        cfg=validate_source(source);sid="s100038-r0-t00630-timing"
        path=source/"states"/(sid+".npz");record,meta=load_state(path)
        tracepath=root/"state_timing/evaluation/traces"/path.name
        with np.load(tracepath) as f:old={k:f[k] for k in f.files}
        doc=json.loads((root/"state_timing/evaluation/evaluated"/(sid+".json")).read_text())
        assert doc["input_sha256"]==digest(path)
        seed=doc["continuation_seed"]
        write_json(out/"manifest.json",dict(state=sid,candidate=5,source_sha256=digest(path),
            trace_sha256=digest(tracepath),config=cfg,continuation_seed=seed,provenance=provenance(),
            protocol="replay saved policy continuation versus unchanged GoalPlanningAgent; same 8s endpoint; end24s"))
        agent=get_agent(cfg)
        from assignment.training.planning.evaluate import scene_goal_frames
        goals,init=scene_goal_frames(cfg["goals"]["path"],meta["scene"])
        agent.reset(goals,init,seed)
        agent.index=meta["goal_index"]
        np.testing.assert_array_equal(agent.goals[agent.index].cpu().numpy(),record["goal"])
        agent.frames=[torch.as_tensor(z,device=agent.device) for z in record["context"][:-1]]
        agent.history=[] # Released policy has context1, current frame is appended once.
        assert agent.policy.cfg.context==1
        agent.executed=[torch.as_tensor(a,device=agent.device) for a in record["past"]]
        env=replay_state(record,meta);sim=env.env
        original_members=current_tower(sim)[2]
        for j,block in enumerate(record["raw"][5]):
            observe_prefix(agent,tile(sim),block)
            for k,action in enumerate(block):
                sim.step(action);n,h,m=current_tower(sim);t=j*5+k+1
                assert n==old["counts"][5,t]
                np.testing.assert_array_equal(h,old["heights"][5,t])
            z=agent._encode(tile(sim)[None])[0].cpu().numpy()
            np.testing.assert_array_equal(z,old["actual"][5,j])
        endpoint=Snapshot(sim);state=integration(sim).copy();frame=tile(sim).copy()
        write_npz(out/"endpoint.npz",dict(integration=state,frame=frame))
        results={}
        for mode in ["policy_replay","world_model_planner"]:
            endpoint.restore(sim)
            np.testing.assert_array_equal(integration(sim),state)
            np.testing.assert_array_equal(tile(sim),frame)
            records=[];actions=[];decisions=[]
            def capture():
                row={k:np.asarray(v).copy() for k,v in sim.history[-1].items() if k.startswith("object_")}
                n,h,m=current_tower(sim)
                row.update(count=np.array(n),height=np.array(h),members=m,
                           retained=np.array(np.sum(m & original_members)))
                records.append(row)
            capture();arm_started=time.perf_counter()
            for j in range(32):
                if mode=="policy_replay":
                    block=old["continuation_actions"][5,j*5:(j+1)*5]
                else:
                    block=agent.step(tile(sim))
                    decisions.append(dict(seconds=8+j*.5,goal_index=int(agent.index),
                        selected_candidate=int(agent.last_distance.argmin()),
                        predicted_goal_distance=float(agent.last_distance.min())))
                for k,action in enumerate(block):
                    sim.step(action);actions.append(action.copy());capture()
                    if mode=="policy_replay":
                        t=81+j*5+k
                        assert int(records[-1]["count"])==old["counts"][5,t]
                        np.testing.assert_array_equal(records[-1]["height"],old["heights"][5,t])
                        assert int(records[-1]["retained"])==old["retained"][5,t]
                write_json(out/"progress.json",dict(arm=mode,completed_blocks=j+1,total_blocks=32))
            arrays={k:np.stack([row[k] for row in records]) for k in records[0]}
            arrays["actions"]=np.stack(actions);arrays["seconds"]=8+np.arange(161)/10
            write_npz(out/(mode+".npz"),arrays);write_json(out/(mode+"-decisions.json"),decisions)
            changes=np.flatnonzero(np.diff(arrays["count"]))+1
            results[mode]=dict(count8=int(arrays["count"][0]),count16=int(arrays["count"][80]),
                count24=int(arrays["count"][160]),transitions=[
                    dict(seconds=float(arrays["seconds"][t]),count=int(arrays["count"][t])) for t in changes],
                elapsed_seconds=time.perf_counter()-arm_started)
            print(mode,json.dumps(results[mode]),flush=True)
        write_json(out/"summary.json",dict(arms=results,policy_trace_exact=True,
            endpoint_identical=True,initial_8s_latents_exact=True,
            elapsed_seconds=time.perf_counter()-started))
    except Exception:
        write_json(out/"failure.json",dict(error=traceback.format_exc()))
        raise
    finally:
        if env is not None:env.close()
if __name__=="__main__":main()
