"""Why did the ranking-only and combined (weight 1) objectives hurt? Manually run diagnostics; trains nothing,
modifies no checkpoint, writes one JSON report.

    python -m scripts.wm_experiments.ranking_diagnostics --out runs/wm-local/diagnostics/ranking.json \
        [--checkpoint runs/wm-local/equal-steps/self-combined-1/screen.pt]

Questions answered (each is a numbered block of the report):
  1. target mismatch   Training ranks candidates by distance to an ANCHOR (the true final latent of another
                       candidate of the same state; train shards carry no subgoal). Validation ranks by the real
                       subgoal. How similar are the two orderings (Spearman, top-1 agreement) on val states?
  2. headroom          The ListNet cross-entropy of a uniform guess over the 15 non-anchor candidates is ln 15 = 2.708.
                       What does a perfect predictor reach (the entropy of the target softmax)? Colab's logged
                       rank_loss sat at 2.77-2.89 for self-combined-1, i.e. ABOVE the uniform guess.
  3. loss magnitudes   Prediction MSE and ranking loss of the released model on training batches.
  4. gradients         Norm of d(prediction loss) and d(ranking loss) w.r.t. the trainable parameters, their ratio and
                       cosine. Colab logged total grad norm 10-47 for combined-1 against 0.004-0.1 for prediction-only
                       runs; clip_grad_norm(1.0) then rescales every update by that factor.
  5. drift (optional)  With --checkpoint: open-loop prediction difference between the checkpoint and the released
                       model on val states, and each one's error against the encoder latents: does ranking
                       optimisation move the predictor away from the latent dynamics?

The encoder and projector are frozen in every variant, so the latent space itself cannot move; what can be damaged
is the predictor's dynamics, which blocks 3-5 quantify. Nothing here changes an objective: if a defect is found it is
reported with the affected runs and fixed only in a NEW, separately named experiment.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from assignment.training.training import jepa
from assignment.training.training.finetune_onpolicy import Train, freeze_for_training, rollout
from assignment.training.training.jepa import load_model
from assignment.training.training.train_wm_strategies import prepare_val
from assignment.training.training.wm_strategies import candidate_ranking, sample_candidates, strategy_loss


def ranks(x):
    return x.argsort(-1).argsort(-1).float()


def target_mismatch(model, args, device, anchors=8):
    val, goal, true = prepare_val(model, args.data, args.goals, device, 'select', args.test_fraction, mapped=True)
    fin = torch.from_numpy(np.asarray(val['tgt'][:, :, -1])).to(device).float()    # (S, K, D)
    s, k, _ = fin.shape
    gen = torch.Generator(device).manual_seed(0)
    rho, top1, ent_gap = [], [], []
    for _ in range(anchors):
        a = torch.randint(k, (s,), device=device, generator=gen)
        anchor = fin[torch.arange(s, device=device), a]
        keep = torch.arange(k, device=device)[None] != a[:, None]
        rest = keep.nonzero()[:, 1].view(s, k - 1)
        rows = torch.arange(s, device=device)[:, None]
        to_anchor = (fin[rows, rest] - anchor[:, None]).square().sum(-1)
        to_goal = true[rows, rest]
        ra, rg = ranks(to_anchor), ranks(to_goal)
        ra, rg = ra - ra.mean(1, keepdim=True), rg - rg.mean(1, keepdim=True)
        rho.append(((ra * rg).sum(1) / (ra.norm(dim=1) * rg.norm(dim=1)).clamp(min=1e-9)).mean().item())
        top1.append((to_anchor.argmin(1) == to_goal.argmin(1)).float().mean().item())
        t = torch.softmax(-to_anchor / to_anchor.std(1, keepdim=True).clamp(min=1e-6), 1)
        ent_gap.append((-(t * t.clamp(min=1e-12).log()).sum(1)).mean().item())
    return dict(states=s, candidates=k, spearman_anchor_vs_subgoal=float(np.mean(rho)),
                top1_anchor_equals_subgoal=float(np.mean(top1)), chance_top1=1 / (k - 1),
                listnet_target_entropy=float(np.mean(ent_gap)), uniform_ce=math.log(k - 1))


def grads(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, params)])


def loss_and_grads(model, train, args, device, batches):
    c, h = model.cfg.context, args.horizon
    params = [q for q in model.parameters() if q.requires_grad]
    gens = [torch.Generator(device).manual_seed(args.seed + i) for i in range(3)]
    out = {k: [] for k in ('pred_loss', 'listnet', 'pairwise', 'g_pred', 'g_listnet', 'g_pairwise', 'cos_pred_listnet',
                           'cos_pred_pairwise', 'ratio_listnet_over_pred', 'ratio_pairwise_over_pred')}
    for _ in range(batches):
        ctx, acts, tgt = train.sample(args.batch, gens[0])
        pred = strategy_loss('self', model, ctx, acts[:, :c - 1 + h], tgt[:, :h]).mean()
        gp = grads(pred, params)
        cands = sample_candidates(train, args.rank_states, args.rank_candidates, gens[2])
        stats = {}
        for kind in ('listnet', 'pairwise'):
            g_anchor = torch.Generator(device).manual_seed(int(gens[1].initial_seed()) + 7)
            rank, _ = candidate_ranking(model, cands[0], cands[1], cands[2][:, :, :h], cands[3][:, :, :h], kind, 1., g_anchor)
            stats[kind] = (rank.item(), grads(rank, params))
        out['pred_loss'].append(pred.item())
        out['g_pred'].append(gp.norm().item())
        for kind in ('listnet', 'pairwise'):
            r, g = stats[kind]
            out[kind].append(r)
            out['g_' + kind].append(g.norm().item())
            out['cos_pred_' + kind].append(torch.nn.functional.cosine_similarity(gp, g, dim=0).item())
            out['ratio_' + kind + '_over_pred'].append(g.norm().item() / max(gp.norm().item(), 1e-12))
    return {k: dict(mean=float(np.mean(v)), std=float(np.std(v))) for k, v in out.items()}


@torch.no_grad()
def drift(model, reference, args, device):
    val, goal, true = prepare_val(reference, args.data, args.goals, device, 'select', args.test_fraction, mapped=True)
    n = min(args.drift_states, len(val['seed']))
    idx = np.random.default_rng(0).choice(len(val['seed']), n, replace=False)
    c, h = reference.cfg.context, args.horizon
    sums = dict(vs_released=torch.zeros(h, device=device), model_vs_truth=torch.zeros(h, device=device),
                released_vs_truth=torch.zeros(h, device=device))
    for i in range(0, n, 16):
        sel = np.sort(idx[i:i + 16])
        ctx = torch.from_numpy(np.stack([np.asarray(val['ctx'][j]) for j in sel])).to(device).float()
        past = torch.from_numpy(np.stack([np.asarray(val['past'][j]) for j in sel])).to(device).float()
        chunks = torch.from_numpy(np.stack([np.asarray(val['chunks'][j]) for j in sel])).to(device).float()
        tgt = torch.from_numpy(np.stack([np.asarray(val['tgt'][j]) for j in sel])).to(device).float()
        b, k = chunks.shape[:2]
        acts = torch.cat([past[:, None].expand(-1, k, -1, -1), chunks[:, :, :h]], 2).flatten(0, 1)
        cx = ctx[:, None].expand(-1, k, -1, -1).flatten(0, 1)
        pm, pr = rollout(model, cx, acts, h), rollout(reference, cx, acts, h)
        t = tgt[:, :, :h].flatten(0, 1)
        sums['vs_released'] += (pm - pr).square().mean(-1).sum(0)
        sums['model_vs_truth'] += (pm - t).square().mean(-1).sum(0)
        sums['released_vs_truth'] += (pr - t).square().mean(-1).sum(0)
    total = n * chunks.shape[1]
    return {k: (v / total).tolist() for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('dataset/onpolicy-smwm-c3'))
    p.add_argument('--goals', type=Path, default=Path('dataset/goals/scripted-val300-every80/goals.npz'))
    p.add_argument('--released', type=Path, default=Path('checkpoints/jepa/smwm-c3/model.pt'))
    p.add_argument('--checkpoint', type=Path, default=None, help='a trained variant for the drift block')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--rank-states', type=int, default=16)
    p.add_argument('--rank-candidates', type=int, default=16)
    p.add_argument('--grad-batches', type=int, default=20)
    p.add_argument('--drift-states', type=int, default=256)
    p.add_argument('--test-fraction', type=float, default=0.5)
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; reports are never overwritten')
    jepa.AMP_OVERRIDE = torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    model, _ = load_model(args.released, device)
    freeze_for_training(model)
    train = Train(args.data, device, 'mmap')
    report = dict(settings=vars(args) | dict(out=str(args.out)), released=str(args.released))
    report['1_2_target_mismatch_and_headroom'] = target_mismatch(model, args, device)
    report['3_4_released_model_losses_and_gradients'] = loss_and_grads(model, train, args, device, args.grad_batches)
    if args.checkpoint:
        trained, _ = load_model(args.checkpoint, device)
        freeze_for_training(trained)
        report['3_4_checkpoint_losses_and_gradients'] = loss_and_grads(trained, train, args, device, args.grad_batches)
        ref, _ = load_model(args.released, device)
        report['5_drift_per_step_mse'] = drift(trained, ref, args, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
