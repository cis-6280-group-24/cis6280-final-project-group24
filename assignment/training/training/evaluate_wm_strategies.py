"""Score world-model checkpoints on the same on-policy validation states with one set of metrics.

For every val state and candidate chunk, the model rolls out open loop from the C real context
latents for the recorded horizon (16 blocks) and is compared with the true encoder latents:

  per_step / h1 / h4 / h16 / final / mean   latent MSE per rollout step (final = last step)
  agree      top-1 ranking accuracy against the true closest-to-subgoal candidate
  pairwise   fraction of candidate pairs ordered like their true subgoal distances (0.5 = chance)
  regret     true-cost regret of the predicted pick, in units of the state's true-cost std

Baselines are just checkpoints: pass the pretrained and the released world models next to the
trained variants. --pred-level (repeatable) overrides the noise level that noise-conditioned
(diffusion-forcing) models assign to their own predictions; other models ignore it.

Example:
  python -m assignment.training.training.evaluate_wm_strategies \
    --data dataset/onpolicy-smwm-c3 --goals dataset/goals/scripted-val300-every80/goals.npz \
    --model pretrain=checkpoints/jepa/smwm-c3/pretrain.pt --model released=checkpoints/jepa/smwm-c3/model.pt \
    --model teacher=runs/wm-teacher/final.pt --model diffusion=runs/wm-diffusion/final.pt \
    --pred-level 0 --pred-level 0.1 --out runs/wm-strategies-eval.json
"""
import argparse
import json
from pathlib import Path

import torch

from assignment.training.training.jepa import load_model
from assignment.training.training.finetune_onpolicy import evaluate
from assignment.training.training.train_wm_strategies import prepare_val

COLUMNS = ('h1', 'h4', 'h16', 'mean', 'agree', 'pairwise', 'regret')


def parse_model(spec):
    name, sep, path = spec.partition('=')
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f'expected NAME=PATH, got {spec!r}')
    return name, Path(path)


def table(rows):
    lines = ['| Model | ' + ' | '.join(COLUMNS) + ' |', '|---|' + '---:|' * len(COLUMNS)]
    for name, out in rows.items():
        lines.append(f'| {name} | ' + ' | '.join(f'{out[k]:.4f}' for k in COLUMNS) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--model', type=parse_model, action='append', required=True, metavar='NAME=PATH')
    p.add_argument('--pred-level', type=float, action='append', default=None,
                   help='Noise level(s) for predicted tokens of noise-conditioned models (default: checkpoint value)')
    p.add_argument('--out', type=Path, default=None, help='Write results JSON here (and a .md table next to it)')
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)
    if args.out is not None and args.out.exists():
        raise SystemExit(f'{args.out} exists; results are never overwritten')
    rows, val = {}, None
    for name, path in args.model:
        model, info = load_model(path, args.device)
        if val is None:  # the encoder is frozen in every variant, so val goals are shared
            val, goal, true = prepare_val(model, args.data, args.goals, args.device)
        levels = (args.pred_level or [model.cfg.noise_pred_level]) if model.cfg.noise_cond else [None]
        for level in levels:
            key = name if level is None or len(levels) == 1 else f'{name}@{level:g}'
            if level is not None:
                model.cfg.noise_pred_level = float(level)
            rows[key] = dict(evaluate(model, val, goal, true, args.device), path=str(path),
                             strategy=info.get('strategy', 'baseline'), step=info.get('step'), pred_level=level)
            print(json.dumps({key: rows[key]}), flush=True)
    print(table(rows))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(data=str(args.data), goals=str(args.goals),
                                            val_states=len(val['seed']), results=rows), indent=1))
        args.out.with_suffix('.md').write_text(table(rows) + '\n')


if __name__ == '__main__':
    main()
