"""Memory-efficient latent/action data for policy training.

`LatentStore` packs only the selected episodes of one or more (cache, latents) sources into
contiguous arrays, on the CPU (default; pinned, gathered per batch) or on the GPU.
`LatentSampler` draws (context latents, target blocks, mask) like `policy.LatentData.sample`,
optionally mixing weighted anchor groups (e.g. successful vs failed episodes, or self-imitation
data). With a single group and the same generator it returns exactly what `LatentData` returns.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import threading

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.policy import episode_limits


def is_success(episode, target=4):
    """Demo reached `target` placed boxes (3,652 of the 9,650 sigma <= 0.04 train episodes)."""
    return (episode.get('placed') or 0) >= target


@dataclass
class EpisodeFilter:
    """Selects episodes by split and sigma. `success_only` drops failed demos only in
    `success_splits` (train by default), so validation keeps every demo and val losses stay
    comparable between success-only and all-data runs."""
    splits: tuple = ('train', 'val')
    max_sigma: float = None
    success_only: bool = False
    success_splits: tuple = ('train',)

    def __call__(self, e):
        return (e['split'] in self.splits and (self.max_sigma is None or (e['sigma'] or 0.) <= self.max_sigma)
                and (not self.success_only or e['split'] not in self.success_splits or is_success(e)))


class LatentStore:
    """Selected episodes of several sources, packed contiguously.

    sources: list of (cache_dir, latents_dir, EpisodeFilter). Action statistics and latent
    statistics come from the first source; later sources must use the same normalization.
    """

    def __init__(self, sources, device='cpu', act_dtype=None):
        self.device = torch.device(device)
        act_dtype = act_dtype or amp_dtype()
        first_cache, first_lat, _ = sources[0]
        index0 = json.loads((Path(first_cache)/'index.json').read_text())
        stats = json.loads((Path(first_lat)/'latents.json').read_text())
        self.dim = stats['dim']
        self.z_mean = torch.tensor(stats['mean'], dtype=torch.float32)
        self.z_std = torch.tensor(stats['std'], dtype=torch.float32)
        self.a_mean = np.tile(np.asarray(index0['action_mean'], np.float32), STRIDE)
        self.a_std = np.tile(np.asarray(index0['action_std'], np.float32), STRIDE)
        zs, acts, self.episodes = [], [], []
        offset = 0
        for src, (cache, latents, keep) in enumerate(sources):
            cache, latents = Path(cache), Path(latents)
            index = json.loads((cache/'index.json').read_text())
            if src and not np.allclose(index['action_mean'], index0['action_mean']):
                raise ValueError(f'{cache} uses different action statistics')
            total = index['frames']
            z_all = np.memmap(latents/'latents.f16', np.float16, 'r', shape=(total, self.dim))
            a_all = np.memmap(cache/'actions.f32', np.float32, 'r', shape=(total, STRIDE*RAW_ACTION_DIM))
            for e, n in zip(index['episodes'], episode_limits(index)):
                if not keep(e):
                    continue
                s, length = e['start'], e['length']
                zs.append(np.asarray(z_all[s:s+length]))
                acts.append(((np.asarray(a_all[s:s+length])-self.a_mean)/self.a_std).astype(np.float32))
                self.episodes.append(dict(source=src, episode_id=e['episode_id'], split=e['split'],
                                          sigma=e['sigma'], placed=e.get('placed'), success=is_success(e),
                                          start=offset, length=length, limit=int(n)))
                offset += length
        self.frames = offset
        z = torch.from_numpy(np.concatenate(zs))
        a = torch.from_numpy(np.concatenate(acts)).to(act_dtype)
        del zs, acts
        first = np.zeros(offset, np.int64)
        limit = np.zeros(offset, np.int64)
        for e in self.episodes:
            first[e['start']:e['start']+e['length']] = e['start']
            limit[e['start']:e['start']+e['length']] = e['start']+e['limit']
        pin = self.device.type == 'cpu' and torch.cuda.is_available()
        put = (lambda t: t.pin_memory()) if pin else (lambda t: t.to(self.device))
        self.z, self.actions = put(z), put(a)
        self.first, self.limit = put(torch.from_numpy(first)), put(torch.from_numpy(limit))
        self.z_mean_d, self.z_std_d = self.z_mean.to(self.device), self.z_std.to(self.device)

    def anchors(self, keep=lambda e: True):
        """Anchor frame indices (frames whose action block is pre-stop) of the episodes kept."""
        parts = [np.arange(e['start'], e['start']+e['limit']) for e in self.episodes if e['limit'] > 0 and keep(e)]
        out = torch.from_numpy(np.concatenate(parts)) if parts else torch.zeros(0, dtype=torch.int64)
        return out.to(self.device)

    def nbytes(self):
        return sum(t.numel()*t.element_size() for t in (self.z, self.actions, self.first, self.limit))


class LatentSampler:
    """Samples batches from weighted anchor groups of a LatentStore.

    groups: list of (anchors, weight). With one group the draw is torch.randint over its anchors,
    exactly as in policy.LatentData. Output tensors are on `out_device`.
    """

    def __init__(self, store, groups, context, horizon, out_device='cuda'):
        self.store, self.context, self.horizon = store, context, horizon
        self.groups = [(a, float(w)) for a, w in groups if len(a)]
        if not self.groups:
            raise ValueError('no anchors selected')
        self.out_device = torch.device(out_device)
        p = torch.tensor([w*len(a) for a, w in self.groups], dtype=torch.float64)
        self.probs = (p/p.sum()).float().to(store.device)
        self.n_anchors = sum(len(a) for a, _ in self.groups)

    def _draw(self, generator, batch):
        dev = self.store.device
        if len(self.groups) == 1:
            a = self.groups[0][0]
            return a[torch.randint(len(a), (batch,), device=dev, generator=generator)]
        which = torch.multinomial(self.probs, batch, replacement=True, generator=generator)
        out = torch.empty(batch, dtype=torch.int64, device=dev)
        for i, (a, _) in enumerate(self.groups):
            m = which == i
            k = int(m.sum())
            if k:
                out[m] = a[torch.randint(len(a), (k,), device=dev, generator=generator)]
        return out

    def sample(self, generator, batch):
        s, dev = self.store, self.store.device
        g = self._draw(generator, batch)
        back = torch.arange(self.context-1, -1, -1, device=dev)
        ctx = torch.maximum(g[:, None]-back, s.first[g][:, None])
        steps = g[:, None]+torch.arange(self.horizon, device=dev)
        lim = s.limit[g][:, None]
        mask = steps < lim
        steps = torch.minimum(steps, lim-1)
        z, a = s.z[ctx], s.actions[steps]
        if dev.type == 'cpu' and self.out_device.type == 'cuda':
            z, a, mask = (t.pin_memory().to(self.out_device, non_blocking=True) for t in (z, a, mask))
        zn = (z.float()-s.z_mean.to(z.device))/s.z_std.to(z.device)
        return zn, a.float(), mask


class Prefetcher:
    """Background thread that keeps `depth` batches ready. Each item carries the sampler
    generator's state *after* that batch was drawn, so resume can continue exactly."""

    def __init__(self, sampler, generator, batch, depth=3):
        self.sampler, self.generator, self.batch = sampler, generator, batch
        self.q = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.error = None  # exception raised in the background thread, re-raised by next()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            stream = torch.cuda.Stream() if torch.cuda.is_available() else None
            while not self.stop.is_set():
                if stream is not None:
                    with torch.cuda.stream(stream):
                        item = self.sampler.sample(self.generator, self.batch)
                    stream.synchronize()
                else:
                    item = self.sampler.sample(self.generator, self.batch)
                state = self.generator.get_state()
                while not self.stop.is_set():
                    try:
                        self.q.put((item, state), timeout=.5)
                        break
                    except queue.Full:
                        pass
        except BaseException as exc:  # keep it for next(); the thread then ends
            self.error = exc

    def next(self, poll=.5):
        """Next (batch, generator state). Raises if the background thread failed or stopped,
        instead of waiting forever for a batch that will never come."""
        while True:
            try:
                return self.q.get(timeout=poll)
            except queue.Empty:
                if self.error is not None:
                    raise RuntimeError('prefetch thread failed') from self.error
                if not self.thread.is_alive():
                    raise RuntimeError('prefetch thread stopped without an error')

    def close(self):
        self.stop.set()
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self.thread.join(timeout=5)
