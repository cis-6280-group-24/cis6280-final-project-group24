"""Hand a trained world model to the closed-loop (Stage 5) evaluation with Jilu's s4a policy and the
original GoalPlanningAgent. Nothing here runs an evaluation; `commands` only prints them.

  check     verify a candidate against the released world model: the encoder, projector and pixel
            statistics must be bit-identical (so the s4a policy, its z_mean/z_std, the goal latents
            and the policy-only agent see exactly the same latents), report which loader can read it,
            what a rollout costs relative to the released model, and the SHA256s
  export    re-save a candidate in the portable load_model format (drops unused diffusion fields),
            refusing anything that fails `check`
  commands  print the official-evaluator commands for the candidate: s4a + GoalPlanningAgent (the
            proposed final configuration with the new world model), optionally the official policy +
            planner, and the paired comparison against the released-world-model runs

Example:
  python -m scripts.wm_experiments.closed_loop check runs/wm-study/equal-steps/self-combined-1/final.pt
  python -m scripts.wm_experiments.closed_loop commands runs/wm-study/equal-steps/self-combined-1/final.pt \
      --name combined1 --workers 10
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from assignment.training.training.jepa import NOISE_KEYS, load_model, portable_config, save_model

RELEASED = 'checkpoints/jepa/smwm-c3/model.pt'
S4A_POLICY = 'assignment/training/shared_data/step-010000.pt'
OFFICIAL_POLICY = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt'
GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'
# Stage 5 protocol and the agent settings of the final evaluation (scripts/final_evaluation/configs.py on
# sarah/final-evaluation): s4a_goal16 = C, official_planner = A.
PROTOCOL = ['--split', 'val', '--start-seed', '100000', '--scenes', '300', '--target-count', '4',
            '--horizon', '1795', '--sample-seeds', '0', '2', '3']
S4A_GOAL_KW = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "noise_scale": 0.5}
OFFICIAL_PLANNER_KW = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}
FROZEN = ('encoder.', 'projector.', 'pixel_mean', 'pixel_std')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check(candidate, reference=RELEASED):
    cand = torch.load(candidate, map_location='cpu', weights_only=False)
    ref = torch.load(reference, map_location='cpu', weights_only=False)
    problems = []
    frozen = [k for k in ref['state_dict'] if k.startswith(FROZEN)]
    for k in frozen:
        if k not in cand['state_dict']:
            problems.append(f'missing frozen tensor {k}')
        elif not torch.equal(cand['state_dict'][k], ref['state_dict'][k]):
            problems.append(f'frozen tensor changed: {k}')
    shared = ('method', 'context', 'image', 'patch', 'dim', 'action_dim', 'action_smoothed', 'proprio_dim')
    for k in shared:
        if cand['config'].get(k) != ref['config'].get(k):
            problems.append(f'config {k}: {cand["config"].get(k)} vs released {ref["config"].get(k)}')
    model, info = load_model(candidate, 'cpu')  # also proves this branch can load it
    noise = bool(model.cfg.noise_cond)
    portable = not any(k in cand['config'] for k in NOISE_KEYS)
    cost = int(model.cfg.noise_sample_steps) if model.cfg.noise_target else 1
    return dict(
        candidate=str(candidate), candidate_sha256=sha256(candidate), reference=str(reference),
        reference_sha256=sha256(reference), frozen_tensors_checked=len(frozen), problems=problems,
        ok=not problems, strategy=info.get('strategy', 'baseline'), objective=info.get('run', {}).get('objective'),
        step=info.get('step'), noise_conditioned=noise, full_diffusion=bool(model.cfg.noise_target),
        loads_on_main=portable and not noise,
        loader=('any checkout (main / sarah/final-evaluation / this branch)' if portable and not noise else
                'this branch only (needs the noise-conditioning code in jepa.py)' if noise else
                'this branch now; `export` makes it loadable on main'),
        rollout_cost_vs_released=cost,
        planner_note=('deterministic predictor: the planner (agent.py -> StackJEPA.rollout) runs unchanged' if not noise
                      else 'simplified diffusion: deterministic rollout with predicted tokens tagged at '
                           f'noise_pred_level={model.cfg.noise_pred_level}; same cost as released' if cost == 1
                      else f'full diffusion: every rollout step runs {cost} denoising predictor calls, so the '
                           f'planner world-model cost grows ~{cost}x; agent_s must be re-measured against the '
                           'official planner (3x rule) and the latent is a deterministic ODE sample, not a mean'))


def cmd_check(a):
    out = check(a.candidate, a.reference)
    print(json.dumps(out, indent=1))
    if not out['ok']:
        raise SystemExit(1)


def cmd_export(a):
    out = check(a.candidate, a.reference)
    if not out['ok']:
        raise SystemExit(f'refusing to export: {out["problems"]}')
    if a.out.exists():
        raise SystemExit(f'{a.out} exists')
    model, info = load_model(a.candidate, 'cpu')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_model(a.out, model, dict(info, exported_from=str(a.candidate), exported_from_sha256=out['candidate_sha256']))
    print(json.dumps(dict(out=str(a.out), sha256=sha256(a.out), config=portable_config(model.cfg)), indent=1))


def evaluator(policy, kind, wm, cfg, out_dir, a):
    cmd = [sys.executable, '-m', 'assignment.training.planning.evaluate', policy, '--kind', kind, '--world-model', wm,
           '--configs', json.dumps(cfg, separators=(',', ':')), *PROTOCOL, '--gpus', a.gpus,
           '--workers', str(a.workers), '--out-dir', str(out_dir)]
    if kind == 'goal':
        cmd[cmd.index('--configs'):cmd.index('--configs')] = ['--goals', a.goals]
    return ' '.join(f"'{x}'" if x.startswith('{') else x for x in cmd)


def cmd_commands(a):
    info = check(a.candidate, a.reference)
    if not info['ok']:
        raise SystemExit(f'candidate fails the frozen-encoder check: {info["problems"]}')
    root = Path(a.out_root) / a.name
    lines = [f'# {a.name}: {info["candidate"]} (sha256 {info["candidate_sha256"][:16]}...)',
             f'# loader: {info["loader"]}', f'# {info["planner_note"]}', '',
             '# 1. Proposed final configuration with the new world model (C: s4a + GoalPlanningAgent, best of 16).',
             '#    Run on the same GPU and worker count as the final-evaluation runs of A and C.',
             evaluator(a.s4a_policy, 'goal', a.candidate, S4A_GOAL_KW, root / 's4a_goal16', a), '']
    if a.official:
        lines += ['# 2. Official policy + original planner with the new world model (A with this WM).',
                  evaluator(a.official_policy, 'goal', a.candidate, OFFICIAL_PLANNER_KW, root / 'official_planner',
                            a), '']
    lines += ['# Paired comparison against the released-world-model C reports of the final evaluation (same',
              '# scenes and sample seeds; episodes are paired on (scene seed, sample seed); one report per seed):',
              'python scripts/compare_evals.py released=<C seed0>.json,<C seed2>.json,<C seed3>.json '
              f'{a.name}={root}/s4a_goal16/<seed0>.json,<seed2>.json,<seed3>.json',
              '',
              '# Compute ratio: mean agent_s of the new C report / mean agent_s of the final-evaluation A report',
              '# (official planner, released world model) measured on the same GPU, GPU count and workers.']
    if info['loads_on_main']:
        lines += ['', '# Alternative for this deterministic checkpoint: the final-evaluation launcher (sarah/final-evaluation),',
                  '# which records the SHA256 and refuses mismatched hashes unless told otherwise:',
                  f'python -m scripts.final_evaluation.launch run --config s4a_goal16 --world-model {a.candidate} '
                  f'--allow-hash-mismatch --out-root runs/final_evaluation_wm/{a.name} --workers {a.workers}',
                  '# (its timing lock then also needs official_planner in that root; run it with the released world',
                  '#  model there only if you want the compute ratio from the launcher itself.)']
    else:
        lines += ['', '# This checkpoint loads only with this branch: run the commands above from a checkout of',
                  '# sarah/wm-training-strategies. The evaluator, agents and planner code there are identical to main',
                  '# (only jepa.py gains the noise-conditioning path), but reports record this branch\'s commit.']
    print('\n'.join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name, fn in (('check', cmd_check), ('export', cmd_export), ('commands', cmd_commands)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument('candidate', type=Path)
        q.add_argument('--reference', type=Path, default=Path(RELEASED))
        if name == 'export':
            q.add_argument('out', type=Path)
        if name == 'commands':
            q.add_argument('--name', required=True, help='Short label for the output directory')
            q.add_argument('--out-root', default='runs/wm-closed-loop')
            q.add_argument('--s4a-policy', default=S4A_POLICY)
            q.add_argument('--official-policy', default=OFFICIAL_POLICY)
            q.add_argument('--goals', default=GOALS)
            q.add_argument('--gpus', default='0')
            q.add_argument('--workers', type=int, default=10)
            q.add_argument('--official', action='store_true', help='Also print the official policy + planner run')
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
