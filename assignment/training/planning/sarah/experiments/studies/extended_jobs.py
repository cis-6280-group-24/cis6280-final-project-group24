"""Worker jobs for the optional extended task oracle; frozen model horizon is 8 s."""
import json
from pathlib import Path
import time
import traceback
import numpy as np

from assignment.training.planning.sarah.experiments.core.continuation import PolicyContinuation, continuation_seed, encode_frames, evaluate_action_set
from assignment.training.planning.sarah.experiments.core.extended_metrics import window_metrics
from assignment.training.planning.sarah.experiments.core.inference import goal_distances, predict, raw_actions
from assignment.training.planning.sarah.experiments.core.io import digest, load_state, write_json, write_npz
from assignment.training.planning.sarah.experiments.core.metrics import diagnose
from assignment.training.planning.sarah.experiments.core.replay import replay_state

_AGENT=None


def continuation_agent(config):
    global _AGENT
    if _AGENT is None:
        from assignment.training.planning.agent import LatentPolicyAgent
        _AGENT=LatentPolicyAgent(config["policy"]["path"],device=config["device"],
                world_model=config["world_model"]["path"],generate=16,execute=1,n_steps=10,lag=0)
    return _AGENT


def extended_job(job):
    source,config,path,out,windows,seed,smoke,verify_order=job
    source,path,out=Path(source),Path(path),Path(out)
    sid=path.stem
    result_path=out/"evaluated"/(sid+".json")
    failure=out/"failures"/(sid+".json")
    input_hash=digest(path)
    if result_path.exists() and not failure.exists():
        doc=json.loads(result_path.read_text())
        if doc["input_sha256"]!=input_hash:
            raise ValueError("Input state changed since evaluation")
        if (out/"traces"/path.name).exists():
            return True
    env=None
    started=time.perf_counter()
    try:
        record,meta=load_state(path)
        for key in ("policy","world_model","goals"):
            if meta[key]["sha256"]!=config[key]["sha256"]:
                raise ValueError(f"State {key} identity differs from collection")
        agent=continuation_agent(config)
        if record["chunks"].shape!=(16,16,125):
            raise ValueError("This diagnostic requires 16 original eight-second candidates")
        raw=raw_actions(record["chunks"],agent.a_mean,agent.a_std)
        np.testing.assert_array_equal(raw,record["raw"])
        # Predict ALL original candidates in the original batch shape even in smoke mode.
        prediction=predict(agent,record["context"],record["past"],record["chunks"])
        scores=goal_distances(agent,prediction,record["goal"])
        np.testing.assert_array_equal(scores,record["baseline_goal_distances"])
        selected=int(meta["baseline_index"])
        ids=np.arange(16)
        if smoke:
            ids=np.array([selected,next(c for c in range(16) if c!=selected)])
            selected=0
        full_old=None
        if (source/"traces"/path.name).exists():
            with np.load(source/"traces"/path.name,allow_pickle=False) as f:
                full_old={k:f[k] for k in f.files}
            np.testing.assert_array_equal(prediction,full_old["predicted"])
        env=replay_state(record,meta)
        cseed=continuation_seed(meta,seed)
        controller=PolicyContinuation(agent)
        initial_latents=record["context"]
        if agent.policy.cfg.context>len(initial_latents):
            initial_latents=encode_frames(agent,record["observation_history"])
        def progress(c):
            write_json(out/"progress"/(sid+".json"),dict(state=sid,
                       candidates_completed=int(np.flatnonzero(ids==ids[c])[0])+1,
                       candidates=len(ids),elapsed_seconds=time.perf_counter()-started))
        data=evaluate_action_set(env.env,raw[ids],controller,windows,cseed,initial_latents,
                                 lambda frames:encode_frames(agent,frames),progress=progress)
        if full_old is not None:
            for key in ("actual","counts","heights","retained"):
                expected=full_old[key][ids]
                observed=data[key] if key=="actual" else data[key][:,:81]
                np.testing.assert_array_equal(observed,expected)
        if verify_order:
            repeated=evaluate_action_set(env.env,raw[ids],controller,windows,cseed,initial_latents,
                                  lambda frames:encode_frames(agent,frames),order=list(reversed(range(len(ids)))))
            for key in ("actual","counts","heights","retained","continuation_actions"):
                np.testing.assert_array_equal(data[key],repeated[key])
        original,original_candidates=diagnose(prediction[ids],data["actual"],record["goal"],
                         data["counts"][:,:81],data["heights"][:,:81],meta["initial_count"],
                         selected,scores[ids])
        states,candidates=window_metrics(data["counts"],data["heights"],data["retained"],
                         meta["initial_count"],selected,windows,scores[ids])
        for row in states:
            row.update(id=sid,scene=meta["scene"],sample_seed=meta["sample_seed"],step=meta["step"],
                       mean_prediction_mse_8s=original["mean_mse"],final_prediction_mse_8s=original["final_mse"],
                       goal_oracle_agreement_8s=original["goal_agreement"],goal_oracle_regret_8s=original["goal_regret"],
                       cumulative_candidate_runtime_seconds=data["cumulative_seconds"][row["seconds"]])
        for row in candidates:
            c=row["candidate"]
            row.update(id=sid,scene=meta["scene"],source_candidate=int(ids[c]),
                       predicted_goal_distance_8s=float(scores[ids[c]]),
                       actual_goal_distance_8s=original_candidates[c]["actual_goal_distance"],
                       prediction_mse_8s=original_candidates[c]["mean_mse"])
        write_npz(out/"traces"/path.name,{k:v for k,v in data.items() if k!="cumulative_seconds"})
        write_json(result_path,dict(schema="extended-task-v1",input_sha256=input_hash,
                   input_path=str(path.resolve()),continuation_seed=cseed,source_candidate_ids=ids.tolist(),
                   original_prediction_blocks=16,original_matches_saved_pilot=full_old is not None,
                   candidate_order_verified=verify_order,elapsed_seconds=time.perf_counter()-started,
                   original=original,states=states,candidates=candidates,
                   selection=meta.get("selection",{"kind":"earliest_qualifying_pilot_state"})))
        if failure.exists():
            failure.unlink()
        return True
    except Exception:
        write_json(failure,dict(state=sid,error=traceback.format_exc(),
                               elapsed_seconds=time.perf_counter()-started))
        return False
    finally:
        if env is not None:
            env.close()
