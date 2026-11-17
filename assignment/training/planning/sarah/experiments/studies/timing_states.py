"""Collect at most a few timing-focused states from existing exact action prefixes.

Negative offsets select a point before an archived higher-count observation.
Positive offsets continue the ORIGINAL GoalPlanningAgent from its saved RNG state.
Neither path uses oracle candidate outcomes to control the baseline.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import time
import numpy as np

from assignment.training.planning.sarah.experiments.core.collect import get_agent
from assignment.training.planning.sarah.experiments.core.continuation import continuation_seed
from assignment.training.planning.sarah.experiments.studies.extended import validate_source
from assignment.training.planning.sarah.experiments.core.inference import capture_sampling,raw_actions
from assignment.training.planning.sarah.experiments.core.io import SCHEMA,digest,load_state,provenance,write_json,write_npz
from assignment.training.planning.sarah.experiments.core.replay import current_tower,integration,new_environment,tile

DEFAULT_REQUESTS=[
    ("s100038-r0-t00645",-40,1),
    ("s100035-r2-t01110",-40,2),
    ("s100035-r2-t01110",80,3),
]


def observe_prefix(agent,frame,raw_block):
    """Replay known actions while updating only observation/action/subgoal history."""
    import torch
    z=agent._encode(frame[None])[0]
    agent.frames=(agent.frames+[z])[-agent.encoder.cfg.context:]
    agent.history=(agent.history+[(z-agent.z_mean)/agent.z_std])[-agent.policy.cfg.context:]
    agent.goal_index(z)
    agent.executed.append(torch.from_numpy(
        (raw_block.reshape(-1)-agent.a_mean)/agent.a_std).to(agent.device))


def collect_request(source,config,source_id,offset,expected_count,out,seed=20261113):
    import torch
    from assignment.training.planning.evaluate import scene_goal_frames
    path=source/"states"/(source_id+".npz")
    record,old=load_state(path)
    target=old["step"]+offset
    if target<10 or target%5:
        raise ValueError("Target must be a full-context five-step boundary")
    agent=get_agent(config)
    goals,init=scene_goal_frames(config["goals"]["path"],old["scene"])
    agent.reset(goals,init,old["episode_seed"])
    env=new_environment(old["scene"],config["task"])
    prefix=[]
    rgb=deque(maxlen=max(agent.encoder.cfg.context,agent.policy.cfg.context))
    started=time.perf_counter()
    try:
        if target+240>env.env.max_steps:
            raise ValueError("Target cannot support a 24-second task evaluation")
        known=min(target,old["step"])
        for t in range(0,known,5):
            frame=tile(env.env);rgb.append(frame)
            block=record["prefix_actions"][t:t+5]
            observe_prefix(agent,frame,block)
            for action in block:
                _,_,terminated,truncated,_=env.step(action)
                prefix.append(action.copy())
                if (terminated or truncated) and len(prefix)<known:
                    raise RuntimeError("Stored prefix ended unexpectedly")
        protocol="fresh_diagnostic_seed_at_replayed_prefix"
        sampling_seed=continuation_seed(dict(old,step=target),seed)
        if target>old["step"]:
            # Exact saved state and RNG are available at this boundary. Continue
            # normal baseline replanning (first block only), not an oracle rollout.
            np.testing.assert_array_equal(integration(env.env),record["integration"])
            np.testing.assert_array_equal(tile(env.env),record["frame"])
            agent.generator.set_state(torch.from_numpy(record["sampler_state"]))
            for t in range(old["step"],target,5):
                frame=tile(env.env);rgb.append(frame)
                block=agent.step(frame)
                if t==old["step"]:
                    np.testing.assert_array_equal(block,record["raw"][old["baseline_index"],0])
                for action in block:
                    _,_,terminated,truncated,_=env.step(action)
                    prefix.append(action.copy())
                    if terminated or truncated:
                        raise RuntimeError("Baseline ended before the requested later observation")
            protocol="saved_baseline_rng_followed_by_normal_replanning"
            sampling_seed=None
        else:
            agent.generator.manual_seed(sampling_seed)
        count,height,_=current_tower(env.env)
        if count!=expected_count:
            raise ValueError(f"Requested height {expected_count}, observed current height {count}; not relabeling")
        frame=tile(env.env);rgb.append(frame)
        state=integration(env.env)
        generator=agent.generator.get_state().cpu().numpy().copy()
        with capture_sampling(agent) as sampled:
            block=agent.step(frame)
        chunks=sampled["chunks"];raw=raw_actions(chunks,agent.a_mean,agent.a_std)
        selected=int(agent.last_distance.argmin())
        np.testing.assert_array_equal(block,raw[selected,0])
        context=np.stack([z.cpu().numpy() for z in agent.frames])
        past=agent.executed[-len(context):-1]
        past=np.stack([a.cpu().numpy() for a in past])
        sid=f"s{old['scene']}-r{old['sample_seed']}-t{target:05d}-timing"
        selection=dict(kind="before_recorded_higher_count_state" if offset<0 else "later_same_height_baseline_state",
                       source_state=source_id,source_sha256=digest(path),source_step=old["step"],
                       source_count=old["initial_count"],offset_control_steps=offset,
                       sampling_protocol=protocol,candidate_seed=sampling_seed)
        meta=dict(old,id=sid,step=target,initial_count=count,initial_height_m=height,
                  goal_index=int(agent.index),baseline_index=selected,selection=selection)
        arrays=dict(metadata=np.array(json.dumps(meta)),integration=state,frame=frame,
                    observation_history=np.stack(rgb),prefix_actions=np.asarray(prefix,np.float32),
                    context=context,past=past,chunks=chunks,raw=raw,
                    goal=agent.goals[agent.index].cpu().numpy(),policy_context=sampled["policy_context"],
                    sampler_state=generator,action_mean=agent.a_mean,action_std=agent.a_std,
                    baseline_goal_distances=agent.last_distance.cpu().numpy())
        write_npz(out/"states"/(sid+".npz"),arrays)
        result=dict(state=sid,scene=old["scene"],initial_count=count,step=target,
                    elapsed_seconds=time.perf_counter()-started,selection=selection)
        write_json(out/"collection"/(sid+".json"),result)
        return result
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1]/"results/pilot")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--request",action="append",nargs=3,metavar=("STATE","OFFSET_STEPS","COUNT"))
    parser.add_argument("--gpu",type=int,default=0)
    args=parser.parse_args()
    os.environ["MUJOCO_GL"]="egl";os.environ["PYOPENGL_PLATFORM"]="egl"
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu);os.environ["MUJOCO_EGL_DEVICE_ID"]=str(args.gpu)
    import torch
    torch.set_num_threads(1)
    requests=[(sid,int(offset),int(count)) for sid,offset,count in args.request] if args.request else DEFAULT_REQUESTS
    if len(requests)>3:parser.error("At most three new timing states in this focused round")
    source,out=args.source.resolve(),args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    config=validate_source(source)
    manifest=dict(schema=SCHEMA,config=config,provenance=provenance(),derived_from=str(source),
                  requests=[list(r) for r in requests])
    p=out/"manifest.json"
    if p.exists() and json.loads(p.read_text())!=manifest:
        parser.error("Output has a different collection plan; use a new directory")
    write_json(p,manifest)
    started=time.perf_counter();results=[]
    for sid,offset,count in requests:
        meta=load_state(source/"states"/(sid+".npz"))[1]
        name=f"s{meta['scene']}-r{meta['sample_seed']}-t{meta['step']+offset:05d}-timing"
        if (out/"collection"/(name+".json")).exists() and (out/"states"/(name+".npz")).exists():
            result=json.loads((out/"collection"/(name+".json")).read_text())
        else:
            result=collect_request(source,config,sid,offset,count,out)
        results.append(result);print(json.dumps(result),flush=True)
    write_json(out/"runtime.json",dict(elapsed_seconds=time.perf_counter()-started,states=len(results)))


if __name__=="__main__":
    main()
