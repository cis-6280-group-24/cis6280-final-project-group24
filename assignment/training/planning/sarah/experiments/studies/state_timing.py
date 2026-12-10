"""Bounded placement-timing diagnostics using exact archived action prefixes."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from assignment.training.planning.sarah.experiments.core.io import SCHEMA, load_state, digest, provenance, write_json, write_npz
from assignment.training.planning.sarah.experiments.studies.extended import validate_source
from assignment.training.planning.sarah.experiments.core.replay import new_environment, integration, tile, current_tower

SOURCES = ("s100035-r0-t00625", "s100035-r2-t01110",
           "s100038-r0-t00645", "s100038-r2-t00695")

def transition_step(counts, target, persistence=5, allow_censored=False):
    """First sustained arrival at the archived final count, after a lower count."""
    for t in range(1, len(counts)-persistence+1):
        if counts[t-1] < target and np.all(np.asarray(counts[t:t+persistence]) >= target):
            return t
    if allow_censored and counts[-1] >= target:
        t=len(counts)-1
        while t>0 and counts[t-1]>=target:t-=1
        if t>0:return t
    raise ValueError("No sustained transition in archived prefix")

def scan(source, out):
    config=validate_source(source)
    started=time.perf_counter()
    selections=[]
    for sid in SOURCES:
        saved=out/"scan"/(sid+".json")
        if saved.exists():
            item=json.loads(saved.read_text())
            if item["source_sha256"]!=digest(source/"states"/(sid+".npz")):
                raise ValueError("Cached scan source changed; use a new output directory")
            item.setdefault("observed_post_transition_steps",item["source_step"]-item["event_step"]+1)
            item.setdefault("transition_right_censored",item["observed_post_transition_steps"]<5)
            selections.append(item);continue
        path=source/"states"/(sid+".npz")
        record,meta=load_state(path)
        env=new_environment(meta["scene"],config["task"])
        rows=[];counts=[];members=[]
        try:
            for t in range(len(record["prefix_actions"])+1):
                rows.append({k:np.asarray(v).copy() for k,v in env.env.history[-1].items()
                             if k.startswith("object_")})
                count,_,member=current_tower(env.env);counts.append(count);members.append(member)
                if t<len(record["prefix_actions"]):env.step(record["prefix_actions"][t])
            np.testing.assert_array_equal(integration(env.env),record["integration"])
            np.testing.assert_array_equal(tile(env.env),record["frame"])
            truth={k:np.stack([row[k] for row in rows]) for k in rows[0]}
            from assignment.training.data.signals import stages,STAGES,row_lifted
            labels=stages(truth)
            event=transition_step(counts,meta["initial_count"],allow_censored=True)
            target=(event-10)//5*5
            if target<10 or counts[target]!=meta["initial_count"]-1 or not 1<=counts[target]<=3:
                raise ValueError("Pre-transition target lacks the expected existing tower")
            added=np.flatnonzero(members[event] & ~members[target])
            if len(added)!=1:raise ValueError("Transition did not add exactly one tower member")
            obj=int(added[0]);row=rows[target];tower_members=members[target]
            top_id=int(np.flatnonzero(tower_members)[np.argmax(row["object_bounds"][tower_members,1,2])])
            xy=float(np.linalg.norm(row["object_pose"][obj,:2]-row["object_pose"][top_id,:2]))
            gap=float(row["object_bounds"][obj,0,2]-row["object_bounds"][top_id,1,2])
            contact=int(row["object_hand_contacts"][obj])
            supported_by=np.flatnonzero(row["object_support"][:,obj]).tolist()
            at_event=rows[event]
            evidence=dict(source_state=sid,source_sha256=digest(path),scene=meta["scene"],
                sample_seed=meta["sample_seed"],source_step=meta["step"],target_step=target,
                initial_count=counts[target],event_step=event,event_count=counts[event],
                lead_seconds=(event-target)/10,observed_post_transition_steps=len(counts)-event,
                transition_right_censored=len(counts)-event<5,object=obj,placement_phase=STAGES[int(labels[target])],
                hand_contacts=contact,lifted=bool(row_lifted(row)[obj]),horizontal_distance_m=xy,
                bottom_to_tower_top_m=gap,supported_by=supported_by,
                event_hand_contacts=int(at_event["object_hand_contacts"][obj]),
                event_supported_by=np.flatnonzero(at_event["object_support"][:,obj]).tolist(),
                endpoint_replay_exact=True,
                method="one_second_before_connected_tower_count_increase_five_steps_or_archive_end",
                near_support=bool(xy<=.12 and abs(gap)<=.15))
            # These are retrospectively selected pre-transition states, not generic
            # placement-attempt labels. Require independent contact/spatial evidence.
            if not evidence["near_support"] or contact==0:
                raise ValueError("Pre-transition approximation lacks held-box proximity evidence: "+str(evidence))
            write_npz(out/"scan"/(sid+".npz"),dict(**truth,counts=np.asarray(counts),
                       tower_members=np.asarray(members),stages=labels))
            write_json(out/"scan"/(sid+".json"),evidence)
            selections.append(evidence);print(json.dumps(evidence),flush=True)
        finally:env.close()
    write_json(out/"selection.json",dict(states=selections,elapsed_seconds=time.perf_counter()-started,
               method="fixed 1.0-1.4 seconds before count increase; five-step persistence where archive allows; five-step action boundary",
               selection_bias="successful observed prefix transitions, two scenes, four episode origins"))
    return selections

def collect(source,out):
    from assignment.training.planning.sarah.experiments.studies.timing_states import collect_request
    selection=json.loads((out/"selection.json").read_text())["states"]
    config=validate_source(source)
    folder=out/"collected";folder.mkdir(parents=True,exist_ok=True)
    manifest=dict(schema=SCHEMA,config=config,provenance=provenance(),derived_from=str(source),
                  placement_selection=selection)
    if (folder/"manifest.json").exists():
        raise ValueError("Collection already exists; preserve it and use saved states")
    write_json(folder/"manifest.json",manifest)
    started=time.perf_counter();results=[]
    for item in selection:
        result=collect_request(source,config,item["source_state"],
            item["target_step"]-item["source_step"],item["initial_count"],folder)
        path=folder/"states"/(result["state"]+".npz")
        arrays,meta=load_state(path)
        meta["selection"]["placement_timing"]=item
        arrays["metadata"]=np.array(json.dumps(meta))
        write_npz(path,arrays)
        # Independent disk replay verifies the newly persisted state and histories.
        from assignment.training.planning.sarah.experiments.core.replay import replay_state
        env=replay_state(arrays,meta);env.close()
        result["placement_timing"]=item;result["independent_replay_exact"]=True
        write_json(folder/"collection"/(result["state"]+".json"),result)
        results.append(result);print(json.dumps(result),flush=True)
    write_json(folder/"runtime.json",dict(elapsed_seconds=time.perf_counter()-started,states=len(results)))


def audit(out):
    """Independently reproduce saved pretrained samples and encode real history."""
    import torch
    from assignment.training.planning.sarah.experiments.core.collect import get_agent
    from assignment.training.planning.sarah.experiments.core.inference import predict,goal_distances,raw_actions
    folder=out/"collected";config=validate_source(folder);agent=get_agent(config)
    checked=[]
    for path in sorted((folder/"states").glob("*.npz")):
        record,meta=load_state(path)
        encoded=np.stack([agent._encode(frame[None])[0].cpu().numpy()
                          for frame in record["observation_history"]])
        np.testing.assert_array_equal(encoded[-len(record["context"]):],record["context"])
        pctx=(torch.as_tensor(encoded[-agent.policy.cfg.context:],device=agent.device)
              -agent.z_mean)/agent.z_std
        np.testing.assert_array_equal(pctx.cpu().numpy(),record["policy_context"])
        raw_past=record["prefix_actions"][-10:].reshape(2,125)
        np.testing.assert_array_equal((raw_past-agent.a_mean)/agent.a_std,record["past"])
        agent.generator.set_state(torch.from_numpy(record["sampler_state"]))
        with torch.no_grad():
            chunks=agent.policy.sample(pctx[None].expand(16,-1,-1),16,agent.n_steps,
                                       agent.lag,agent.generator).cpu().numpy()
        np.testing.assert_array_equal(chunks,record["chunks"])
        np.testing.assert_array_equal(raw_actions(chunks,agent.a_mean,agent.a_std),record["raw"])
        prediction=predict(agent,record["context"],record["past"],chunks)
        np.testing.assert_array_equal(goal_distances(agent,prediction,record["goal"]),
                                      record["baseline_goal_distances"])
        checked.append(path.stem)
    write_json(out/"audit.json",dict(states=checked,history_exact=True,samples_exact=True,
        action_history_exact=True,normalization_exact=True,world_model_scores_exact=True,
        policy=config["policy"],world_model=config["world_model"],
        prediction_horizon_seconds=8,policy_context=agent.policy.cfg.context,
        world_model_context=agent.encoder.cfg.context))
    print("Independent pretrained audit passed for",len(checked),"states",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["scan","collect","audit"])
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1]/"results/pilot")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"results/state_timing")
    args=parser.parse_args()
    os.environ["MUJOCO_GL"]="egl";os.environ["PYOPENGL_PLATFORM"]="egl"
    os.environ["CUDA_VISIBLE_DEVICES"]="0";os.environ["MUJOCO_EGL_DEVICE_ID"]="0"
    import torch
    torch.set_num_threads(1)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.phase=="scan":scan(args.source.resolve(),out)
    elif args.phase=="collect":collect(args.source.resolve(),out)
    else:audit(out)

if __name__=="__main__":main()
