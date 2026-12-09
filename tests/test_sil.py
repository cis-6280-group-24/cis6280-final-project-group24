"""Tests for self-imitation data: evaluate.write_record -> scripts/pack_sil.py -> LatentStore."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.evaluate import write_record
from assignment.training.training.policy import episode_limits
from assignment.training.training.policy_data import EpisodeFilter, LatentSampler, LatentStore
from tests.test_policy_data import D, make_cache

A = STRIDE*RAW_ACTION_DIM
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pack_sil', ROOT/'scripts'/'pack_sil.py')
pack_sil = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack_sil)


def fake_episode(rng, steps):
    """Latents/actions as run_episode records them: one row per started block plus a final frame."""
    blocks = -(-steps//STRIDE)
    z = [rng.normal(size=D).astype(np.float32) for _ in range(blocks+1)]
    a = [rng.uniform(-1, 1, size=A).astype(np.float32) for _ in range(blocks)]+[np.zeros(A, np.float32)]
    return z, a


class SilPackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cache, self.lat, _ = make_cache(root/'ref')
        self.rec = root/'rec'
        rng = np.random.default_rng(1)
        self.eps = {}
        for seed, steps, success, final in [(500000, 1795, False, 2), (500001, 1203, True, 4),
                                            (500002, 900, True, 4), (500003, 1795, False, 4)]:
            z, a = fake_episode(rng, steps)
            write_record(self.rec, seed, 0, z, a, steps=steps, success=success, max_placed=final, final_count=final)
            self.eps[seed] = (np.stack(z).astype(np.float16), np.stack(a), steps)

    def tearDown(self):
        self.tmp.cleanup()

    def test_record_files(self):
        names = sorted(f.name for f in self.rec.iterdir())
        self.assertEqual(names, [f'ep-s50000{i}-p0.npz' for i in range(4)])  # no .tmp leftovers

    def test_pack_roundtrip(self):
        out = Path(self.tmp.name)/'pack'
        counts = pack_sil.pack([self.rec], out, self.cache, self.lat)
        self.assertEqual((counts['files'], counts['success'], counts['kept']), (4, 2, 2))
        index = json.loads((out/'cache'/'index.json').read_text())
        ref = json.loads((self.cache/'index.json').read_text())
        self.assertEqual(index['action_mean'], ref['action_mean'])
        stats = json.loads((out/'latents'/'latents.json').read_text())
        self.assertEqual(stats['mean'], json.loads((self.lat/'latents.json').read_text())['mean'])
        z_all = np.fromfile(out/'latents'/'latents.f16', np.float16).reshape(-1, D)
        a_all = np.fromfile(out/'cache'/'actions.f32', np.float32).reshape(-1, A)
        self.assertEqual(len(z_all), index['frames'])
        limits = episode_limits(index)
        for e, n in zip(index['episodes'], limits):
            z, a, steps = self.eps[e['scene_seed']]
            np.testing.assert_array_equal(z_all[e['start']:e['start']+e['length']], z)
            np.testing.assert_array_equal(a_all[e['start']:e['start']+e['length']], a)
            self.assertEqual(n, steps//STRIDE)  # only fully executed blocks become targets
            self.assertTrue(e['split'] == 'train' and e['placed'] == 4)

        # Loads as an --extra-data source next to the reference demos, with the demos' normalization
        store = LatentStore([(self.cache, self.lat, EpisodeFilter(('train',))), (out/'cache', out/'latents', EpisodeFilter(('train',)))])
        sil = [e for e in store.episodes if e['source'] == 1]
        self.assertEqual(len(sil), 2)
        e = sil[0]
        a_mean, a_std = np.tile(ref['action_mean'], STRIDE), np.tile(ref['action_std'], STRIDE)
        got = store.actions[e['start']:e['start']+e['limit']].float().numpy()
        want = (a_all[:e['limit']]-a_mean)/a_std
        np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2)  # bf16 storage
        sampler = LatentSampler(store, [(store.anchors(lambda x: x['source'] == 1), 1.)], 3, 16, 'cpu')
        zn, act, mask = sampler.sample(torch.Generator().manual_seed(0), 64)
        self.assertEqual(tuple(zn.shape), (64, 3, D))
        self.assertTrue(mask[:, 0].all())

    def test_min_final_any_outcome(self):
        out = Path(self.tmp.name)/'pack3'
        counts = pack_sil.pack([self.rec], out, self.cache, self.lat, min_final=3, require_success=False)
        self.assertEqual(counts['kept'], 3)


if __name__ == '__main__':
    unittest.main()
