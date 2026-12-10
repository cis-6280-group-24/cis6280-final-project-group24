"""python -m assignment.training.planning.sarah.experiments --help"""
import argparse
import json
from pathlib import Path

from assignment.training.planning.sarah.experiments.core.io import SCHEMA, identity, provenance, write_json
from assignment.training.planning.sarah.experiments.core.workers import map_jobs

DEFAULT_OUT = Path(__file__).resolve().parents[1]/"results"


def parser():
    p = argparse.ArgumentParser(description="Frozen-model stacking diagnostics, no training.")
    p.add_argument("mode", choices=("collect", "evaluate", "run", "report"))
    p.add_argument("--policy", type=Path)
    p.add_argument("--world-model", type=Path)
    p.add_argument("--goals", type=Path)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--scenes", type=int, default=3)
    p.add_argument("--scene-seeds", type=int, nargs="+")
    p.add_argument("--sample-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--horizon-blocks", type=int, default=16)
    p.add_argument("--episode-steps", type=int, default=1795)
    p.add_argument("--heights", type=int, nargs="+", default=[0,1,2,3])
    p.add_argument("--per-height", type=int, default=2, help="Per scene AND policy seed")
    p.add_argument("--interval-blocks", type=int, default=16)
    p.add_argument("--tau", type=float, default=.25)
    p.add_argument("--n-steps", type=int, default=10, help="Diffusion solver steps")
    p.add_argument("--lag", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--gpus", default="0")
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--verify-replay", action="store_true", help="Repeat all candidates in reverse order")
    p.add_argument("--smoke", action="store_true", help="One scene, two candidates, two future blocks, 30 steps")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    out = args.out.resolve()
    if args.mode == "report":
        from assignment.training.planning.sarah.experiments.core.report import report
        report(out)
        return
    if args.smoke:
        args.scenes, args.candidates, args.horizon_blocks = 1, 2, 2
        args.episode_steps, args.per_height, args.interval_blocks = 30, 1, 1
        args.heights, args.sample_seeds, args.workers = [0], [0], 1
        args.verify_replay = True
        if args.scene_seeds:
            args.scene_seeds = args.scene_seeds[:1]
    if min(args.scenes,args.candidates,args.horizon_blocks,args.episode_steps,args.per_height,
           args.interval_blocks,args.workers,args.n_steps) < 1:
        p.error("Counts, horizons, workers, and solver steps must be positive")
    if not set(args.heights) <= {0,1,2,3} or args.lag < 0 or args.tau < 0:
        p.error("Heights must be 0..3; lag and tau must be nonnegative")
    if any(s < 0 for s in args.sample_seeds):
        p.error("Sample seeds must be nonnegative")
    gpus = [int(g) for g in args.gpus.split(",")]
    manifest_path = out/"manifest.json"
    if args.mode == "evaluate":
        if not manifest_path.exists():
            p.error("Run collect first, or use run")
        manifest = json.loads(manifest_path.read_text())
        config = manifest["config"]
        current = provenance()
        if current != manifest["provenance"]:
            p.error("Code/assets/package versions changed; use a new collection directory")
        if args.device != config["device"]:
            p.error("Evaluation device must match collection; pass --device explicitly")
        for key in ("policy","world_model","goals"):
            if identity(config[key]["path"]) != config[key]:
                p.error(f"{key} artifact changed since collection")
    else:
        if not all((args.policy,args.world_model,args.goals)):
            p.error("collect/run require --policy, --world-model, and --goals")
        config = dict(policy=identity(args.policy), world_model=identity(args.world_model),
                      goals=identity(args.goals), device=args.device,
                      software_fixture=(args.policy.parent/"FIXTURE_ONLY.json").exists(),
                      planner=dict(candidates=args.candidates, generate=args.horizon_blocks,
                                   execute=1, n_steps=args.n_steps, lag=args.lag, tau=args.tau),
                      task=dict(target_count=4, horizon=args.episode_steps, terminate_on_ground=False),
                      heights=sorted(set(args.heights)), per_height=args.per_height,
                      interval_blocks=args.interval_blocks)
        manifest = dict(schema=SCHEMA, config=config, provenance=provenance())
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            p.error("Existing collection has different configuration/provenance; choose a new --out")
        write_json(manifest_path, manifest)
        import numpy as np
        with np.load(args.goals, allow_pickle=False) as goals:
            available = goals["seeds"].tolist()
        seeds = args.scene_seeds or available[:args.scenes]
        if not set(seeds) <= set(available):
            p.error("Requested scenes are missing from goals.npz")
        seeds = list(dict.fromkeys(seeds))
        sample_seeds = list(dict.fromkeys(args.sample_seeds))
        from assignment.training.planning.sarah.experiments.core.collect import collect_episode
        results = map_jobs(collect_episode, [(config,s,r,str(out)) for s in seeds for r in sample_seeds],
                           args.workers,gpus,args.device)
        print(json.dumps(dict(episodes=len(results), collected=sum(len(r["state_ids"]) for r in results))),
              flush=True)
    if args.mode in ("evaluate","run"):
        from assignment.training.planning.sarah.experiments.core.evaluate import evaluate_state
        states = sorted((out/"states").glob("*.npz"))
        results = map_jobs(evaluate_state,
                           [(config,str(s),str(out),args.verify_replay) for s in states],
                           args.workers,gpus,args.device)
        from assignment.training.planning.sarah.experiments.core.report import report
        report(out)
        print(json.dumps(dict(states=len(states), evaluated=sum(results), failed=results.count(False))),
              flush=True)
        if not states:
            raise SystemExit("No qualifying states; inspect collection coverage or extend scene selection")
        if not all(results):
            raise SystemExit("Some states failed; see failures/*.json (not included as successful results)")


if __name__ == "__main__":
    main()
