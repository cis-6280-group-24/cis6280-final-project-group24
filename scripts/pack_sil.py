#!/usr/bin/env python3
"""Pack episodes recorded with `evaluate.py --record DIR` into the demo cache format, so
`train_policy.py --extra-data OUT/cache:OUT/latents[:WEIGHT]` can train on them.

Writes OUT/cache/{index.json, actions.f32} and OUT/latents/{latents.f16, latents.json}.
Action and latent statistics are copied from the reference demo cache and latents, so the
normalization is identical to the demos. Every packed episode gets split 'train', sigma 0.

    python scripts/pack_sil.py runs/policy/stage5/sil --out runs/policy/stage5/sil-pack \
        --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3
"""
import argparse
import json
from pathlib import Path

import numpy as np


def pack(record_dirs, out, ref_cache, ref_latents, min_final=4, require_success=True):
    files = sorted(f for d in record_dirs for f in Path(d).glob('ep-*.npz') if not f.name.endswith('.tmp.npz'))
    ref_index = json.loads((Path(ref_cache)/'index.json').read_text())
    ref_stats = json.loads((Path(ref_latents)/'latents.json').read_text())
    act_dim = ref_index.get('action_dim', len(ref_index['action_mean'])*ref_index.get('stride', 5))
    kept, episodes, offset = [], [], 0
    counts = dict(files=len(files), success=0, kept=0)
    for f in files:
        with np.load(f) as d:
            meta = json.loads(str(d['meta']))
            z, a = d['latents'], d['actions']
        counts['success'] += bool(meta['success'])
        if (require_success and not meta['success']) or meta['final_count'] < min_final:
            continue
        if z.shape[0] != a.shape[0] or z.shape[1] != ref_stats['dim'] or a.shape[1] != act_dim:
            raise ValueError(f'{f}: unexpected shapes {z.shape} {a.shape}')
        episodes.append(dict(episode_id=f'sil-s{meta["scene_seed"]:06d}-p{meta["sample_seed"]}', root=str(f.parent),
                             split='train', scene_seed=meta['scene_seed'], start=offset, length=int(z.shape[0]),
                             control_steps=int(meta['steps']), sigma=0.0, outcome='sil_success' if meta['success'] else 'sil',
                             placed=int(meta['final_count']), max_placed=int(meta['max_placed'])))
        kept.append((z, a))
        offset += z.shape[0]
    counts['kept'] = len(episodes)
    if not episodes:
        raise SystemExit(f'no episodes kept: {counts}')
    out = Path(out)
    (out/'cache').mkdir(parents=True, exist_ok=True)
    (out/'latents').mkdir(parents=True, exist_ok=True)
    acts = np.memmap(out/'cache'/'actions.f32', np.float32, 'w+', shape=(offset, act_dim))
    lats = np.memmap(out/'latents'/'latents.f16', np.float16, 'w+', shape=(offset, ref_stats['dim']))
    for e, (z, a) in zip(episodes, kept):
        lats[e['start']:e['start']+e['length']] = z
        acts[e['start']:e['start']+e['length']] = a
    acts.flush()
    lats.flush()
    index = {k: ref_index[k] for k in ('schema', 'stride', 'frame_shape', 'views', 'action_mean', 'action_std') if k in ref_index}
    index['action_dim'] = act_dim
    index.update(roots=sorted({str(Path(d)) for d in record_dirs}), frames=offset, episodes=episodes,
                 sil=dict(min_final=min_final, require_success=require_success, **counts))
    (out/'cache'/'index.json').write_text(json.dumps(index, indent=1))
    stats = dict(ref_stats, frames=offset, source='sil', reference=str(ref_latents))
    (out/'latents'/'latents.json').write_text(json.dumps(stats, indent=1))
    return dict(counts, frames=offset)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('records', nargs='+', type=Path, help='Directories written by evaluate.py --record')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True, help='Reference demo cache (action statistics)')
    p.add_argument('--latents', type=Path, required=True, help='Reference latents (latent statistics)')
    p.add_argument('--min-final', type=int, default=4, help='Keep episodes with at least this many boxes at the end')
    p.add_argument('--any-outcome', action='store_true', help='Do not require success (use with --min-final)')
    args = p.parse_args()
    print(json.dumps(pack(args.records, args.out, args.cache, args.latents, args.min_final, not args.any_outcome)))


if __name__ == '__main__':
    main()
