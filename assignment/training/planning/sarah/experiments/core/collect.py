"""Collect diagnostic states from the unchanged GoalPlanningAgent."""
from pathlib import Path
import json
import numpy as np
from assignment.training.planning.sarah.experiments.core.inference import capture_sampling, raw_actions
from assignment.training.planning.sarah.experiments.core.io import SCHEMA, write_npz, write_json
from assignment.training.planning.sarah.experiments.core.replay import current_tower, integration, new_environment, tile

_AGENT = None


def get_agent(config):
    global _AGENT
    if _AGENT is None:
        from assignment.training.planning.agent import GoalPlanningAgent
        _AGENT = GoalPlanningAgent(config["policy"]["path"], device=config["device"],
                                  world_model=config["world_model"]["path"], **config["planner"])
    return _AGENT


def collect_episode(job):
    config, scene, sample_seed, out = job
    from assignment.training.planning.evaluate import scene_goal_frames
    out = Path(out)
    episode_id = f"s{scene}-r{sample_seed}"
    marker = out/"episodes"/f"{episode_id}.json"
    if marker.exists():
        old = json.loads(marker.read_text())
        if all((out/"states"/f"{sid}.npz").exists() for sid in old["state_ids"]):
            return old
    agent = get_agent(config)
    goals, init = scene_goal_frames(config["goals"]["path"], scene)
    seed = int(scene + 1_000_000*sample_seed)
    agent.reset(goals, init, seed)
    env = new_environment(scene, config["task"])
    sim = env.env
    prefix, rgb_history, ids = [], [], []
    kept = {height: 0 for height in config["heights"]}
    last = {height: -config["interval_blocks"]*5 for height in kept}
    try:
        for step in range(0, config["task"]["horizon"], 5):
            frame = tile(sim)
            rgb_history = (rgb_history+[frame])[-max(agent.encoder.cfg.context, agent.policy.cfg.context):]
            count, height, _ = current_tower(sim)
            eligible = (count in kept and kept[count] < config["per_height"]
                        and step-last[count] >= config["interval_blocks"]*5
                        and step+agent.generate*5 <= min(config["task"]["horizon"], sim.max_steps))
            state = integration(sim) if eligible else None
            generator = agent.generator.get_state().cpu().numpy().copy() if eligible else None
            with capture_sampling(agent) as captured:
                block = agent.step(frame)
            if eligible and len(agent.frames) == agent.encoder.cfg.context:
                chunks = captured["chunks"]
                raw = raw_actions(chunks, agent.a_mean, agent.a_std)
                selected = int(agent.last_distance.argmin()) if agent.candidates > 1 else 0
                if not np.array_equal(block, raw[selected, 0]):
                    raise RuntimeError("Captured actions differ from the baseline's deployed block")
                context = np.stack([x.cpu().numpy() for x in agent.frames])
                past = agent.executed[-len(context):-1] if len(context)>1 else []
                past = np.stack([x.cpu().numpy() for x in past]) if past else np.empty((0,125),np.float32)
                sid = f"{episode_id}-t{step:05d}"
                meta = dict(schema=SCHEMA, id=sid, scene=int(scene), sample_seed=int(sample_seed),
                            episode_seed=seed, step=step, initial_count=count, initial_height_m=height,
                            goal_index=int(agent.index), baseline_index=selected, task=config["task"],
                            planner=config["planner"], policy=config["policy"], world_model=config["world_model"],
                            goals=config["goals"], device=config["device"])
                arrays = dict(metadata=np.array(json.dumps(meta)), integration=state, frame=frame,
                              observation_history=np.stack(rgb_history),
                              prefix_actions=np.asarray(prefix, np.float32).reshape(-1,25),
                              context=context, past=past, chunks=chunks, raw=raw,
                              goal=agent.goals[agent.index].cpu().numpy(),
                              policy_context=captured["policy_context"], sampler_state=generator,
                              action_mean=agent.a_mean, action_std=agent.a_std,
                              baseline_goal_distances=agent.last_distance.cpu().numpy()
                              if agent.candidates > 1 else np.empty(0, np.float32))
                write_npz(out/"states"/f"{sid}.npz", arrays)
                ids.append(sid)
                kept[count] += 1
                last[count] = step
            # Oracle execution happens only later, in independent environments.
            done = False
            for action in block:
                if len(prefix) >= config["task"]["horizon"]:
                    done = True
                    break
                _, _, terminated, truncated, _ = env.step(action)
                prefix.append(action.copy())
                if terminated or truncated:
                    done = True
                    break
            # Targeted collection can stop once every requested per-episode quota is met.
            if done or all(n >= config["per_height"] for n in kept.values()):
                break
        result = dict(episode=episode_id, scene=int(scene), sample_seed=int(sample_seed),
                      state_ids=ids, counts=kept, control_steps=len(prefix))
        write_json(marker, result)
        return result
    finally:
        env.close()
