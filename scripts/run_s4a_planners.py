"""Fixed paired planner screening; writes each episode once and a final comparison.
No training, video recording, GPU monitoring, or overwriting of previous runs.
Run as python -m scripts.run_s4a_planners --out <new-directory>.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import numpy as np
from assignment.training.planning.evaluate import run_episode, init_worker, summarize, code_version

BASE = dict(generate=16, execute=1, noise_scale=.5, n_steps=10, lag=0)
GOAL = dict(BASE, candidates=16, tau=.25)
METHODS = {
    'policy_only': ('df', BASE),
    'goal16': ('goal', GOAL),
    'goal32': ('goal', dict(GOAL, candidates=32)),
    'sequential16': ('sequential', GOAL),
    'elite32': ('elite', dict(GOAL, elites=4, per_elite=4, sigma=.3, control_extra=0)),
    'action_mppi': ('mppi', dict(GOAL, samples=32, iters=2, sigma=.3, sigma_decay=.5,
                               lam=.1, smooth=4, beta=.1, w_traj=0., w_next=0.,
                               select='mean', warm_start=True)),
    'noise_mppi': ('mppi_noise', dict(GOAL, samples=16, iters=1, sigma=.5,
                                   sigma_decay=.5, lam=.1, select='min')),
}


def write_new(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)


def compare(out, reports):
    names = list(reports)
    keys = sorted((e['scene_seed'], reports[names[0]]['sample_seed']) for e in reports[names[0]]['episodes'])
    values = {}
    table = []
    for name, r in reports.items():
        es = sorted(r['episodes'], key=lambda e:e['scene_seed'])
        assert [(e['scene_seed'], r['sample_seed']) for e in es] == keys
        values[name] = np.array([e['max_placed'] for e in es], float)
        table.append(dict(method=name, episodes=len(es), mean_boxes=float(values[name].mean()),
                          reached_four=float(np.mean(values[name] >= 4)),
                          final_success=float(np.mean([e['success'] for e in es])),
                          mean_agent_s=float(np.mean([e['agent_s'] for e in es]))))
    rng = np.random.default_rng(1234)
    idx = rng.integers(len(keys), size=(10000, len(keys)))
    comparisons = []
    for ref in ('policy_only', 'goal16'):
        for name in names:
            if name == ref:
                continue
            diff = values[name]-values[ref]
            boot = diff[idx].mean(1)
            comparisons.append(dict(method=name, reference=ref, delta=float(diff.mean()),
                                    ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                                    wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                                    losses=int((diff < 0).sum())))
    write_new(out/'comparison.json', dict(results=table, comparisons=comparisons,
              note='Exploratory fixed 32-scene screen; unadjusted paired bootstrap intervals, one policy seed. Not B300.'))
    lines = ['# s4a paired planner screen', '',
             '| Method | Mean boxes | Four reached | Final success | Agent s/episode |',
             '|---|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['method']} | {r['mean_boxes']:.3f} | {r['reached_four']:.1%} | {r['final_success']:.1%} | {r['mean_agent_s']:.1f} |")
    lines += ['', '| Method vs reference | Delta boxes | 95% CI | Win / tie / loss |', '|---|---:|---|---|']
    for c in comparisons:
        lines.append(f"| {c['method']} vs {c['reference']} | {c['delta']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {c['wins']} / {c['ties']} / {c['losses']} |")
    lines += ['', 'Same checkpoint, scene seeds, world model, goals, horizon 1795, noise_scale 0.5 and fp32 policy decoding.',
              'World-model autocast follows main. Agent timing includes GPU work and contention with other workers.',
              'Candidate/rollout budgets differ by method; this is an effectiveness comparison, not equal-compute ranking.',
              'Exploratory screen only: one sampling seed and multiple comparisons. Confirm winners on fresh scenes/seeds.',
              'Oracle-gap analysis is privileged diagnostic analysis, not a deployable planner, and is excluded.']
    with (out/'comparison.md').open('x') as f:
        f.write('\n'.join(lines)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/home/sarah/projects/cis6280-final-project'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scenes', type=int, default=32)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--sample-seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    policy=args.root/'assignment/training/shared_data/step-010000.pt'
    wm=args.root/'checkpoints/jepa/smwm-c3/model.pt'
    goals=args.root/'dataset/goals/scripted-val300-every80/goals.npz'
    with np.load(goals) as f:
        seeds=sorted(map(int, f['seeds']))[:args.scenes]
    assert len(seeds) == args.scenes
    task=dict(target_count=4,horizon=args.horizon,terminate_on_ground=False)
    signature={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (policy,wm,goals)}
    manifest=dict(code=code_version(), methods=METHODS, seeds=seeds, sample_seed=args.sample_seed,
                  task=task, workers=args.workers, files=signature, protocol='fixed-screen-v1',
                  policy_precision='float32', world_model_precision='main amp_dtype()', resolution=128)
    write_new(args.out/'manifest.json',manifest)
    ctx=mp.get_context('spawn')
    reports={}
    failures=[]
    with ProcessPoolExecutor(args.workers,mp_context=ctx,initializer=init_worker,
                             initargs=(ctx.Value('i',0),[0])) as pool:
        for name,(kind,config) in METHODS.items():
            started=time.time()
            directory=args.out/name
            directory.mkdir()
            jobs={pool.submit(run_episode,(kind,str(policy),str(wm),config,seed,task,128,None,
                                           str(goals),args.sample_seed)): seed for seed in seeds}
            episodes=[]
            for future in as_completed(jobs):
                seed=jobs[future]
                try:
                    episode=future.result()
                    write_new(directory/f'{seed}.json',episode)
                    episodes.append(episode)
                except Exception:
                    error=dict(method=name,scene_seed=seed,error=traceback.format_exc())
                    write_new(directory/f'{seed}.error.json',error)
                    failures.append(error)
            if len(episodes) == len(seeds):
                episodes.sort(key=lambda e:e['scene_seed'])
                summary=summarize(episodes,4)
                summary['mean_max_placed']=float(np.mean([e['max_placed'] for e in episodes]))
                report=dict(code=manifest['code'],kind=kind,policy=str(policy),world_model=str(wm),
                            config=config,sample_seed=args.sample_seed,task=task,summary=summary,
                            wall_s=round(time.time()-started,1),episodes=episodes)
                write_new(args.out/f'{name}.json',report)
                reports[name]=report
    if failures:
        write_new(args.out/'errors.json',failures)
        raise SystemExit(f'{len(failures)} episodes failed; inspect errors.json; no incomplete ranking produced')
    compare(args.out,reports)
    print(args.out/'comparison.md',flush=True)


if __name__ == '__main__':
    main()
