"""Tests for policy_data (packed loader), --init pos expansion and resumable training."""
import json
from pathlib import Path
import argparse
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.policy import DFPolicy, LatentData, PolicyConfig
from assignment.training.training.policy_data import EpisodeFilter, LatentSampler, LatentStore, Prefetcher
from assignment.training.training.train_policy import expand_state_dict, jsonable_args, parse_extra

D = 8
A = STRIDE*RAW_ACTION_DIM
ROOT = Path(__file__).resolve().parents[1]


def make_cache(root, n_eps=12, seed=0):
    """Synthetic cache + latents in the derived/ format; episodes vary in split, sigma and success."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    cache, lat = root/'cache', root/'latents'
    cache.mkdir(parents=True)
    lat.mkdir()
    episodes, start = [], 0
    for i in range(n_eps):
        length = int(rng.integers(8, 20))
        control = int(rng.integers(STRIDE*(length//2), STRIDE*length))
        episodes.append(dict(episode_id=f'ep{i}', split=['train', 'train', 'val', 'test'][i % 4],
                             sigma=[0., .02, .1][i % 3], placed=4 if i % 5 in (0, 2) else i % 4,
                             start=start, length=length, control_steps=control, scene_seed=400000+i))
        start += length
    actions = rng.normal(size=(start, A)).astype(np.float32)
    z = rng.normal(size=(start, D)).astype(np.float16)
    actions.tofile(cache/'actions.f32')
    z.tofile(lat/'latents.f16')
    (cache/'index.json').write_text(json.dumps(dict(
        frames=start, episodes=episodes, action_mean=rng.normal(size=RAW_ACTION_DIM).tolist(),
        action_std=(1+rng.random(RAW_ACTION_DIM)).tolist())))
    (lat/'latents.json').write_text(json.dumps(dict(
        model='toy', dim=D, mean=rng.normal(size=D).tolist(), std=(1+rng.random(D)).tolist())))
    return cache, lat, episodes


class LoaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cache, cls.lat, cls.eps = make_cache(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, max_sigma, context):
        old = LatentData(self.cache, self.lat, 'train', context, 16, 'cpu', max_sigma)
        store = LatentStore([(self.cache, self.lat, EpisodeFilter(('train', 'val'), max_sigma))], 'cpu')
        new = LatentSampler(store, [(store.anchors(lambda e: e['split'] == 'train'), 1.)], context, 16, 'cpu')
        self.assertEqual(new.n_anchors, len(old.anchors))
        for seed in range(3):
            a = old.sample(torch.Generator().manual_seed(seed), 64)
            b = new.sample(torch.Generator().manual_seed(seed), 64)
            for x, y in zip(a, b):
                self.assertTrue(torch.equal(x, y))

    def test_matches_original_loader(self):
        for max_sigma in (None, .04):
            for context in (1, 3):
                self.compare(max_sigma, context)

    def test_packs_only_selected_episodes(self):
        keep = EpisodeFilter(('train',), .04, success_only=True)
        store = LatentStore([(self.cache, self.lat, keep)], 'cpu')
        want = [e for e in self.eps if keep(e)]
        self.assertEqual([e['episode_id'] for e in store.episodes], [e['episode_id'] for e in want])
        self.assertTrue(all(e['placed'] >= 4 for e in store.episodes))
        self.assertEqual(store.frames, sum(e['length'] for e in want))

    def test_success_only_keeps_all_val_demos(self):
        # --success-only filters train demos only; val keeps failed demos so val losses stay comparable.
        store = LatentStore([(self.cache, self.lat, EpisodeFilter(('train', 'val'), success_only=True))], 'cpu')
        all_val = [e['episode_id'] for e in self.eps if e['split'] == 'val']
        self.assertTrue(any(e['split'] == 'val' and e['placed'] < 4 for e in self.eps))  # fixture has failures
        self.assertEqual([e['episode_id'] for e in store.episodes if e['split'] == 'val'], all_val)
        train = [e for e in store.episodes if e['split'] == 'train']
        self.assertTrue(train and all(e['success'] for e in train))
        ref = LatentStore([(self.cache, self.lat, EpisodeFilter(('train', 'val')))], 'cpu')
        is_val = lambda e: e['split'] == 'val'
        self.assertEqual(len(store.anchors(is_val)), len(ref.anchors(is_val)))

    def test_context_never_crosses_episodes(self):
        store = LatentStore([(self.cache, self.lat, EpisodeFilter(('train', 'val')))], 'cpu')
        s = LatentSampler(store, [(store.anchors(), 1.)], 3, 16, 'cpu')
        g = torch.Generator().manual_seed(0)
        for _ in range(20):
            idx = s._draw(g, 32)
            ctx = torch.maximum(idx[:, None]-torch.arange(2, -1, -1), store.first[idx][:, None])
            self.assertTrue((store.first[ctx] == store.first[idx][:, None]).all())

    def test_weighted_groups(self):
        store = LatentStore([(self.cache, self.lat, EpisodeFilter(('train',)))], 'cpu')
        succ = store.anchors(lambda e: e['success'])
        fail = store.anchors(lambda e: not e['success'])
        s = LatentSampler(store, [(succ, 3.), (fail, 1.)], 1, 16, 'cpu')
        want = 3*len(succ)/(3*len(succ)+len(fail))
        idx = s._draw(torch.Generator().manual_seed(0), 40000)
        got = float(torch.isin(idx, succ).float().mean())
        self.assertAlmostEqual(got, want, delta=.01)


class FailingSampler:
    """Returns `ok` batches, then raises."""
    def __init__(self, ok=2):
        self.ok = ok

    def sample(self, generator, batch):
        if self.ok == 0:
            raise ValueError('broken batch')
        self.ok -= 1
        torch.rand(1, generator=generator)
        return torch.zeros(batch)


class PrefetcherTest(unittest.TestCase):
    def next_with_deadline(self, fetch, timeout=10.):
        """Call fetch.next() in a thread so a hang fails the test instead of blocking the suite."""
        out = {}

        def run():
            try:
                out['value'] = fetch.next()
            except BaseException as exc:
                out['error'] = exc
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(timeout)
        self.assertFalse(t.is_alive(), 'Prefetcher.next() hung after the background thread failed')
        if 'error' in out:
            raise out['error']
        return out['value']

    def test_error_in_thread_is_raised(self):
        fetch = Prefetcher(FailingSampler(ok=2), torch.Generator().manual_seed(0), 4, depth=3)
        try:
            for _ in range(2):  # batches drawn before the failure are still delivered
                batch, _ = self.next_with_deadline(fetch)
                self.assertEqual(batch.shape, (4,))
            with self.assertRaises(RuntimeError) as ctx:
                self.next_with_deadline(fetch)
            self.assertIsInstance(ctx.exception.__cause__, ValueError)
        finally:
            fetch.close()


class ArgsJsonTest(unittest.TestCase):
    def test_extra_data_paths_are_serializable(self):
        args = argparse.Namespace(out=Path('runs/x'), extra_data=[parse_extra('sil/cache:sil/latents:0.5')],
                                  success_only=True, lr=1e-4)
        out = jsonable_args(args)
        json.dumps(out)  # must not raise
        self.assertEqual(out['extra_data'], [['sil/cache', 'sil/latents', 0.5]])
        self.assertEqual(out['out'], 'runs/x')


class InitTest(unittest.TestCase):
    def test_pos_expansion(self):
        torch.manual_seed(0)
        c1 = DFPolicy(PolicyConfig(latent_dim=D, context=1, horizon=4, dim=32, depth=2, heads=2, mlp=64))
        cfg3 = PolicyConfig(latent_dim=D, context=3, horizon=4, dim=32, depth=2, heads=2, mlp=64)
        c3 = DFPolicy(cfg3)
        c3.load_state_dict(expand_state_dict(c1.state_dict(), c1.cfg.__dict__, cfg3))
        pos1, pos3 = c1.pos.detach(), c3.pos.detach()
        for i in range(3):
            self.assertTrue(torch.equal(pos3[:, i], pos1[:, 0]))
        self.assertTrue(torch.equal(pos3[:, 3:], pos1[:, 1:]))
        for k, v in c1.state_dict().items():
            if k != 'pos':
                self.assertTrue(torch.equal(v, c3.state_dict()[k]), k)

    def test_bias_makes_duplicated_frames_exact(self):
        """With obs_logit_bias = -log 3, three identical frames give exactly the c1 velocity;
        without it they do not (duplicated keys triple the attention mass on the observation)."""
        torch.manual_seed(0)
        kw = dict(latent_dim=D, horizon=4, dim=32, depth=2, heads=2, mlp=64)
        c1 = DFPolicy(PolicyConfig(context=1, **kw))
        for p in c1.parameters():  # AdaLN-zero init would make every block an identity
            torch.nn.init.normal_(p, std=.2)
        z = torch.randn(5, 1, D)
        x, t = torch.randn(5, 4, A), torch.rand(5, 4)
        ref = c1(z, x, t)
        diffs = {}
        for bias in (0., -float(np.log(3))):
            cfg3 = PolicyConfig(context=3, obs_logit_bias=bias, **kw)
            c3 = DFPolicy(cfg3)
            c3.load_state_dict(expand_state_dict(c1.state_dict(), c1.cfg.__dict__, cfg3))
            diffs[bias] = float((c3(z.expand(-1, 3, -1), x, t)-ref).abs().max())
        self.assertLess(diffs[-float(np.log(3))], 1e-5)
        self.assertGreater(diffs[0.], 1e-3)

    def test_shape_mismatch_is_rejected(self):
        c1 = DFPolicy(PolicyConfig(latent_dim=D, context=1, horizon=4, dim=32, depth=1, heads=2, mlp=64))
        with self.assertRaises(ValueError):
            expand_state_dict(c1.state_dict(), c1.cfg.__dict__,
                              PolicyConfig(latent_dim=D, context=3, horizon=4, dim=64, depth=1, heads=2, mlp=64))


@unittest.skipUnless(torch.cuda.is_available(), 'train_policy needs CUDA')
class ResumeTest(unittest.TestCase):
    def run_train(self, cache, lat, out, *extra):
        cmd = [sys.executable, '-m', 'assignment.training.training.train_policy', '--cache', str(cache),
               '--latents', str(lat), '--out', str(out), '--context', '3', '--horizon', '4', '--dim', '32',
               '--depth', '1', '--heads', '2', '--batch', '16', '--steps', '40', '--warmup', '5',
               '--eval-every', '20', '--last-every', '10', '--save-every', '10', '--keep-last', '1',
               '--save-steps', '20', *extra]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])

    def test_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, lat, _ = make_cache(tmp)
            for device in ('cpu', 'cuda'):
                a, b = Path(tmp)/f'a-{device}', Path(tmp)/f'b-{device}'
                self.run_train(cache, lat, a, '--data-device', device)
                self.run_train(cache, lat, b, '--data-device', device, '--stop-at', '15')
                self.assertFalse((b/'policy.pt').exists())
                self.run_train(cache, lat, b, '--data-device', device, '--resume')
                wa = torch.load(a/'policy.pt', weights_only=False)['state_dict']
                wb = torch.load(b/'policy.pt', weights_only=False)['state_dict']
                for k in wa:
                    torch.testing.assert_close(wa[k], wb[k], rtol=1e-4, atol=1e-5, msg=f'{device} {k}')
                # milestone kept, rotated checkpoints: only the newest non-milestone one remains
                self.assertEqual(sorted(f.name for f in a.glob('step-*.pt')), ['step-000020.pt', 'step-000040.pt'])

    def test_extra_data_and_success_only_run_json(self):
        # End to end: --extra-data writes run.json, and --success-only keeps the same val set.
        with tempfile.TemporaryDirectory() as tmp:
            cache, lat, _ = make_cache(tmp)
            a, b = Path(tmp)/'all', Path(tmp)/'succ'
            self.run_train(cache, lat, a, '--steps', '20', '--data-device', 'cpu')
            self.run_train(cache, lat, b, '--steps', '20', '--data-device', 'cpu', '--success-only',
                           '--extra-data', f'{cache}:{lat}:0.5')
            ra, rb = (json.loads((d/'run.json').read_text()) for d in (a, b))
            self.assertEqual(rb['args']['extra_data'], [[str(cache), str(lat), 0.5]])
            self.assertEqual(rb['val_anchors'], ra['val_anchors'])
            self.assertLess(rb['train_success_episodes'], ra['train_episodes'])


if __name__ == '__main__':
    unittest.main()
