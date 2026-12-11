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
from assignment.training.training.train_wm_strategies import PARTS, prepare_val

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


def load_models(specs):
    """[(name, path, model on CPU, info)] for NAME=PATH specs."""
    return [(name, path, *load_model(path, 'cpu')) for name, path in specs]


def resolve_test_fraction(loaded, requested=None):
    """The test fraction the trained checkpoints were split with; refuses mixtures and overrides that
    would move model-selection scenes into the test set. Baselines carry none (default 0.5)."""
    stored = {info['run']['test_fraction'] for _, _, _, info in loaded if 'test_fraction' in info.get('run', {})}
    if len(stored) > 1:
        raise SystemExit(f'checkpoints were trained with different test splits: {sorted(stored)}')
    if requested is not None and stored and stored != {requested}:
        raise SystemExit(f'--test-fraction {requested} differs from training ({stored.pop()}); the test '
                         'scenes would overlap scenes used for model selection')
    return requested if requested is not None else (stored.pop() if stored else .5)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--model', type=parse_model, action='append', required=True, metavar='NAME=PATH')
    p.add_argument('--pred-level', type=float, action='append', default=None,
                   help='Noise level(s) for predicted tokens of noise-conditioned models (default: checkpoint value)')
    p.add_argument('--sample-steps', type=int, default=None,
                   help='Denoising steps per latent for full diffusion-forcing models (default: checkpoint value)')
    p.add_argument('--split', choices=PARTS, default='test',
                   help='Val scene partition to score: test (held out from model selection, default), select, all')
    p.add_argument('--test-fraction', type=float, default=None,
                   help='Must match training; defaults to the value stored in the trained checkpoints')
    p.add_argument('--out', type=Path, default=None, help='Write results JSON here (and a .md table next to it)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--precision', choices=('auto', 'fp32'), default='auto')
    p.add_argument('--mmap-data', action='store_true')
    p.add_argument('--eval-chunk', type=int, default=256)
    args = p.parse_args(argv)
    if args.eval_chunk < 1:
        p.error('--eval-chunk must be positive')
    if args.precision == 'fp32':
        from assignment.training.training import jepa
        jepa.AMP_OVERRIDE = torch.float32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.out is not None and args.out.exists():
        raise SystemExit(f'{args.out} exists; results are never overwritten')
    loaded = load_models(args.model)
    fraction = resolve_test_fraction(loaded, args.test_fraction)
    rows, val = {}, None
    for name, path, model, info in loaded:
        model = model.to(args.device)
        if model.cfg.noise_target and args.sample_steps is not None:
            model.cfg.noise_sample_steps = args.sample_steps
        if val is None:  # the encoder is frozen in every variant, so val goals are shared
            val, goal, true = prepare_val(model, args.data, args.goals, args.device, args.split, fraction, mapped=args.mmap_data)
        levels = (args.pred_level or [model.cfg.noise_pred_level]) if model.cfg.noise_cond else [None]
        for level in levels:
            key = name if level is None or len(levels) == 1 else f'{name}@{level:g}'
            if level is not None:
                model.cfg.noise_pred_level = float(level)
            rows[key] = dict(evaluate(model, val, goal, true, args.device, chunk=args.eval_chunk), path=str(path),
                             strategy=info.get('strategy', 'baseline'), step=info.get('step'), pred_level=level,
                             sample_steps=model.cfg.noise_sample_steps if model.cfg.noise_target else None)
            print(json.dumps({key: rows[key]}), flush=True)
        model.cpu()
    print(table(rows))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(data=str(args.data), goals=str(args.goals), split=args.split,
                                            test_fraction=fraction, states=len(val['seed']),
                                            scenes=sorted(set(int(s) for s in val['seed'])), results=rows), indent=1))
        args.out.with_suffix('.md').write_text(table(rows) + '\n')


if __name__ == '__main__':
    main()
