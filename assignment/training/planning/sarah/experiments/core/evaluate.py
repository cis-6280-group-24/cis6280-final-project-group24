"""Independent simulator oracles; they never feed information into the planner."""
from pathlib import Path
import json
import traceback
import numpy as np
from assignment.training.planning.sarah.experiments.core.collect import get_agent
from assignment.training.planning.sarah.experiments.core.inference import goal_distances, predict, raw_actions
from assignment.training.planning.sarah.experiments.core.io import SCHEMA, digest, load_state, write_json, write_npz
from assignment.training.planning.sarah.experiments.core.metrics import diagnose
from assignment.training.planning.sarah.experiments.core.replay import execute_candidates, replay_state


def evaluate_state(job):
    config, state_path, out, verify = job
    state_path, out = Path(state_path), Path(out)
    sid = state_path.stem
    result_path = out/"evaluated"/f"{sid}.json"
    state_hash = digest(state_path)
    failure_path = out/"failures"/f"{sid}.json"
    if (result_path.exists() and (out/"traces"/f"{sid}.npz").exists()
            and not failure_path.exists()):
        old = json.loads(result_path.read_text())
        if old["state_sha256"] != state_hash:
            raise ValueError(f"State changed since evaluation: {sid}; use a fresh output")
        if not verify or old.get("replay_order_verified", False):
            return True
    env = None
    try:
        record, meta = load_state(state_path)
        agent = get_agent(config)
        raw = raw_actions(record["chunks"], agent.a_mean, agent.a_std)
        np.testing.assert_array_equal(raw, record["raw"])
        prediction = predict(agent, record["context"], record["past"], record["chunks"])
        predicted_dist = goal_distances(agent, prediction, record["goal"])
        if len(record["baseline_goal_distances"]):
            np.testing.assert_allclose(predicted_dist, record["baseline_goal_distances"], rtol=1e-5, atol=1e-6)
        env = replay_state(record, meta)
        def encode(frames):
            return agent._encode(frames).cpu().numpy()
        actual, counts, heights, retained = execute_candidates(env.env, raw, encode)
        if verify:
            repeated = execute_candidates(env.env, raw, encode, reversed(range(len(raw))))
            for expected, observed in zip((actual, counts, heights, retained), repeated):
                np.testing.assert_array_equal(expected, observed)
        state, candidates = diagnose(prediction, actual, record["goal"], counts, heights,
                                     meta["initial_count"], meta["baseline_index"], predicted_dist)
        state.update(id=sid, scene=meta["scene"], sample_seed=meta["sample_seed"],
                     step=meta["step"], goal_index=meta["goal_index"])
        for c, row in enumerate(candidates):
            row.update(state_id=sid, scene=meta["scene"], initial_count=meta["initial_count"],
                       final_initial_members_retained=int(retained[c,-1]),
                       minimum_initial_members_retained=int(retained[c].min()))
        # Keep full latent/physical traces for audit, never videos.
        write_npz(out/"traces"/f"{sid}.npz", dict(predicted=prediction, actual=actual,
                  counts=counts, heights=heights, retained=retained))
        write_json(result_path, dict(schema=SCHEMA, state_sha256=state_hash,
                   replay_order_verified=bool(verify), state=state, candidates=candidates))
        if failure_path.exists():
            failure_path.unlink()
        return True
    except Exception:
        write_json(out/"failures"/f"{sid}.json",
                   dict(id=sid, state_sha256=state_hash, error=traceback.format_exc()))
        return False
    finally:
        if env is not None:
            env.close()
