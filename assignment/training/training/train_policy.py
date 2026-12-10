"""Stage 3. Train the diffusion-forcing latent policy (single GPU).

Checkpoints hold EMA weights plus everything the closed-loop agent needs
(encoder path, latent mean/std, and action mean/std).

Memory: only the selected episodes are loaded (see policy_data.LatentStore). By default they
stay in pinned CPU memory and batches are gathered by a prefetch thread (--data-device cpu);
--data-device cuda keeps them on the GPU instead.

Long runs: `last.pt` (model, EMA, optimizer, scheduler, step and RNG states) is written every
--last-every steps, and --resume continues from it exactly. --stop-at N ends the run at step N
without changing the learning-rate schedule of --steps, so a run can be extended in pieces.
EMA checkpoints are kept at every --save-steps milestone; --save-every checkpoints are rotated
(only the newest --keep-last are kept).
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch

from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, PolicyConfig, save_policy
from assignment.training.training.policy_data import EpisodeFilter, LatentSampler, LatentStore, Prefetcher, \
    is_success


@torch.no_grad()
def evaluate(model, val, data_gen, model_gen, batch=4096):
    z, actions, mask = val.sample(data_gen, batch)
    dtype = amp_dtype(training=True)
    with autocast(dtype):
        loss = float(model.loss(z, actions, mask, model_gen))
        out = dict(val_loss=loss)
        for h in sorted({1, 4, model.cfg.horizon}):
            for lag in (0, 1) if h > 1 else (0,):
                pred = model.sample(z, h, lag=lag, generator=model_gen)
                err = (pred-actions[:, :h]).square().mean(-1)
                m = mask[:, :h]
                out[f'mse_h{h}_lag{lag}_first'] = float(err[:, 0][m[:, 0]].mean())
                out[f'mse_h{h}_lag{lag}_all'] = float((err*m).sum()/m.sum())
    return out


def expand_state_dict(sd, old_cfg, cfg):
    """Policy weights for context cfg.context from a checkpoint with context old_cfg['context'].

    Only `pos` (1, C+H, d) depends on the context length. The old observation slots are aligned
    with the newest new slots; extra older slots copy the old oldest slot. Action slots are copied.
    """
    for k in ('latent_dim', 'action_dim', 'horizon', 'dim', 'depth', 'heads', 'mlp'):
        if old_cfg[k] != getattr(cfg, k):
            raise ValueError(f'--init checkpoint has {k}={old_cfg[k]}, model has {getattr(cfg, k)}')
    old_c, new_c = old_cfg['context'], cfg.context
    if old_c == new_c:
        return sd
    sd = dict(sd)
    pos = sd['pos']
    obs, act = pos[:, :old_c], pos[:, old_c:]
    idx = [max(0, i-(new_c-old_c)) for i in range(new_c)]
    sd['pos'] = torch.cat([obs[:, idx], act], 1)
    return sd


def gpu_status():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
        t, clk, pw, mem = [x.strip() for x in out.splitlines()[0].split(',')]
        return dict(gpu_temp=int(t), gpu_clock=int(clk), gpu_power=float(pw), gpu_mem_used_mib=int(mem))
    except Exception:
        return {}


def dir_gb(path):
    return round(sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())/1e9, 3)


def atomic_save(obj, path):
    tmp = path.with_name('.tmp-'+path.name)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse_extra(spec):
    parts = spec.split(':')
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError('--extra-data expects CACHE:LATENTS[:WEIGHT]')
    return Path(parts[0]), Path(parts[1]), float(parts[2]) if len(parts) == 3 else 1.


def jsonable_args(args):
    """argparse namespace as JSON-safe values (Paths, also inside --extra-data tuples, become strings)."""
    return json.loads(json.dumps(vars(args), default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=1)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=200000, help='Length of the LR schedule')
    p.add_argument('--stop-at', type=int, default=None, help='End the run at this step (schedule unchanged)')
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--save-every', type=int, default=20000, help='Rotated checkpoints (see --keep-last)')
    p.add_argument('--keep-last', type=int, default=2)
    p.add_argument('--save-steps', default='', help='Comma-separated milestone steps whose checkpoints are kept')
    p.add_argument('--last-every', type=int, default=500, help='Write the resumable last.pt every N steps')
    p.add_argument('--resume', action='store_true', help='Continue from <out>/last.pt if it exists')
    p.add_argument('--init', type=Path, default=None, help='Initial weights from a policy checkpoint '
                   '(the context length may differ; pos is expanded)')
    p.add_argument('--init-bias', choices=('auto', 'off'), default='auto',
                   help="auto: when --init expands the context from C0 to C frames, add a fixed -log(C/C0) "
                        "logit offset on observation keys so identical frames reproduce the C0-frame policy")
    p.add_argument('--max-sigma', type=float, default=None, help='Train only on episodes with action noise <= this')
    p.add_argument('--success-only', action='store_true', help='Train only on demos that placed 4 boxes')
    p.add_argument('--success-weight', type=float, default=1., help='Draw anchors of successful demos this '
                   'many times as often as failed ones (1 = uniform over anchors)')
    p.add_argument('--extra-data', type=parse_extra, nargs='*', default=[],
                   help='Additional CACHE:LATENTS[:WEIGHT] sources (all their train episodes); WEIGHT '
                        'scales their anchor sampling probability relative to the main data')
    p.add_argument('--data-device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--prefetch', type=int, default=3, help='Batches prepared ahead (CPU data only)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    stop_at = min(args.stop_at or args.steps, args.steps)
    milestones = {int(s) for s in args.save_steps.split(',') if s.strip()}

    t_load = time.time()
    main_keep = EpisodeFilter(('train', 'val'), args.max_sigma, args.success_only)
    sources = [(args.cache, args.latents, main_keep)]
    sources += [(c, l, EpisodeFilter(('train',))) for c, l, _ in args.extra_data]
    store = LatentStore(sources, args.data_device)
    train_main = lambda e: e['source'] == 0 and e['split'] == 'train'
    groups = []
    if args.success_weight != 1 and not args.success_only:
        groups += [(store.anchors(lambda e: train_main(e) and e['success']), args.success_weight),
                   (store.anchors(lambda e: train_main(e) and not e['success']), 1.)]
    else:
        groups += [(store.anchors(train_main), 1.)]
    for i, (_, _, w) in enumerate(args.extra_data, 1):
        groups.append((store.anchors(lambda e, i=i: e['source'] == i), w))
    train = LatentSampler(store, groups, args.context, args.horizon, device)
    # Validation: all val demos of the main source with the same sigma filter, also with --success-only
    # (EpisodeFilter only drops failed *train* demos), so val_loss is comparable across runs;
    # plus the successful ones only (val_loss_success).
    val_all = LatentSampler(store, [(store.anchors(lambda e: e['source'] == 0 and e['split'] == 'val'), 1.)],
                            args.context, args.horizon, device)
    val_succ_anchors = store.anchors(lambda e: e['source'] == 0 and e['split'] == 'val' and e['success'])
    val_succ = LatentSampler(store, [(val_succ_anchors, 1.)], args.context, args.horizon, device) \
        if len(val_succ_anchors) else None
    load_s = time.time()-t_load

    stats = json.loads((args.latents/'latents.json').read_text())
    ck = torch.load(args.init, map_location=device, weights_only=False) if args.init else None
    bias = 0.
    if ck is not None:
        bias = ck['config'].get('obs_logit_bias', 0.)
        if args.init_bias == 'auto' and args.context > ck['config']['context']:
            bias -= math.log(args.context/ck['config']['context'])
    cfg = PolicyConfig(latent_dim=stats['dim'], context=args.context, horizon=args.horizon, dim=args.dim,
                       depth=args.depth, heads=args.heads, mlp=4*args.dim, obs_logit_bias=bias)
    model = DFPolicy(cfg).to(device)
    if ck is not None:
        model.load_state_dict(expand_state_dict(ck['state_dict'], ck['config'], cfg))
        del ck
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay_params, other_params = [], []
    for name, prm in model.named_parameters():
        (decay_params if prm.ndim >= 2 and name != 'pos' else other_params).append(prm)
    opt = torch.optim.AdamW([dict(params=decay_params, weight_decay=args.weight_decay),
                             dict(params=other_params, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    n_succ = sum(e['success'] for e in store.episodes if train_main(e))
    info = dict(args=jsonable_args(args), encoder=stats['model'],
                latents=str(args.latents), z_mean=stats['mean'], z_std=stats['std'],
                action_mean=store.a_mean.tolist(), action_std=store.a_std.tolist(),
                train_anchors=train.n_anchors, val_anchors=val_all.n_anchors,
                train_episodes=sum(train_main(e) for e in store.episodes), train_success_episodes=n_succ,
                extra_episodes=sum(e['source'] > 0 for e in store.episodes),
                group_probs=train.probs.tolist(), data_device=args.data_device,
                data_gb=round(store.nbytes()/1e9, 3), data_load_s=round(load_s, 1),
                parameters=sum(prm.numel() for prm in model.parameters()))

    data_dev = store.device
    data_gen = torch.Generator(data_dev).manual_seed(args.seed)
    noise_gen = torch.Generator(device).manual_seed(args.seed+1)
    start = 0
    last_path = args.out/'last.pt'
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        if st['config'] != asdict(cfg):
            raise SystemExit(f'{last_path} has config {st["config"]}, this run {asdict(cfg)}')
        model.load_state_dict(st['model'])
        ema.load_state_dict(st['ema'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        data_gen.set_state(st['data_gen'].cpu())
        noise_gen.set_state(st['noise_gen'].cpu())
        torch.set_rng_state(st['torch_rng'].cpu())
        start = st['step']
        info['resumed_from'] = start
    run_json = dict(config=asdict(cfg), **info)
    (args.out/('run.json' if start == 0 else f'run-resume{start:06d}.json')).write_text(json.dumps(run_json, indent=1))
    print(json.dumps(dict(stage='start', step=start, **{k: info[k] for k in (
        'train_anchors', 'val_anchors', 'train_episodes', 'train_success_episodes', 'data_gb', 'data_load_s',
        'parameters')})), flush=True)

    fetch = Prefetcher(train, data_gen, args.batch, args.prefetch) if data_dev.type == 'cpu' else None
    data_state = data_gen.get_state()

    def next_batch():
        nonlocal data_state
        if fetch is None:
            batch = train.sample(data_gen, args.batch)
            data_state = data_gen.get_state()
            return batch
        batch, data_state = fetch.next()
        return batch

    def run_eval():
        vgen = torch.Generator(data_dev)
        mgen = torch.Generator(device)
        vgen.manual_seed(1234)
        mgen.manual_seed(1234)
        out = evaluate(ema, val_all, vgen, mgen)
        if val_succ is not None:
            vgen.manual_seed(1234)
            mgen.manual_seed(1234)
            with autocast(dtype):
                z, a, m = val_succ.sample(vgen, 4096)
                out['val_loss_success'] = float(ema.loss(z, a, m, mgen))
        return out

    def save_last(step):
        atomic_save(dict(step=step, config=asdict(cfg), model=model.state_dict(), ema=ema.state_dict(),
                         opt=opt.state_dict(), sched=sched.state_dict(), data_gen=data_state,
                         noise_gen=noise_gen.get_state(), torch_rng=torch.get_rng_state()), last_path)

    log = open(args.out/'train-log.jsonl', 'a')
    if start == 0:
        row = dict(step=0, eval=run_eval(), **gpu_status())
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row)+'\n')
        log.flush()
    torch.cuda.reset_peak_memory_stats()
    t0, running, wait = time.time(), [], 0.
    try:
        for step in range(start+1, stop_at+1):
            tw = time.time()
            z, actions, mask = next_batch()
            wait += time.time()-tw
            with autocast(dtype):
                loss = model.loss(z, actions, mask, noise_gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
            opt.step()
            sched.step()
            with torch.no_grad():
                ema_decay = min(args.ema, (1+step)/(10+step))
                for e, m in zip(ema.parameters(), model.parameters()):
                    e.lerp_(m, 1-ema_decay)
            running.append((loss.item(), grad))
            if step % 100 == 0 or step == stop_at:
                loss_avg, grad_avg = [sum(v)/len(v) for v in zip(*running)]
                dt = time.time()-t0
                row = dict(step=step, loss=loss_avg, grad_norm=grad_avg, lr=sched.get_last_lr()[0],
                           steps_per_s=len(running)/dt, data_wait=round(wait/dt, 3),
                           gpu_mem_peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2), **gpu_status())
                running, t0, wait = [], time.time(), 0.
                if step % args.eval_every == 0 or step == stop_at or step in milestones:
                    row['eval'] = run_eval()
                    print(json.dumps(row), flush=True)
                log.write(json.dumps(row)+'\n')
                log.flush()
            saved = False
            if step in milestones:
                save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
                saved = True
            if step % args.save_every == 0 and step not in milestones:
                save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step, rotated=True))
                rotated = sorted(f for f in args.out.glob('step-*.pt')
                                 if int(f.stem[5:]) not in milestones and int(f.stem[5:]) % args.save_every == 0)
                for f in rotated[:-args.keep_last]:
                    f.unlink()
                saved = True
            if step % args.last_every == 0 or step == stop_at:
                save_last(step)
                saved = True
            if saved:
                usage = shutil.disk_usage(args.out)
                log.write(json.dumps(dict(step=step, out_gb=dir_gb(args.out),
                                          disk_free_gb=round(usage.free/1e9, 2)))+'\n')
                log.flush()
    finally:
        if fetch is not None:
            fetch.close()
    if stop_at == args.steps:
        save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))


if __name__ == '__main__':
    main()
