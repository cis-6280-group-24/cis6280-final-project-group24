import unittest

import numpy as np

from scripts.progress_cost_eval import MLP, Ridge, bootstrap, cross_val_predict, features, gains, pick_by, scene_folds


class ProgressCostEval(unittest.TestCase):
    def test_folds_are_grouped_by_scene_and_cover_all_states(self):
        seeds = np.repeat(np.arange(10), 7)
        folds = scene_folds(seeds, 3, np.random.default_rng(0))
        self.assertTrue(np.array_equal(np.sum(folds, 0), np.ones(len(seeds))))
        for f in folds:
            self.assertFalse(set(seeds[f]) & set(seeds[~f]))

    def test_pick_prefers_boxes_then_height(self):
        pred = np.array([[[1., .5], [2., .1], [2., .3]], [[0., .9], [0., .2], [0., .1]]])
        self.assertEqual(pick_by(pred).tolist(), [2, 0])

    def test_gains_random_is_mean_over_candidates(self):
        val = dict(cnt=np.array([[1, 2, 3, 2]], np.int8), cnt0=np.array([1], np.int8))
        self.assertAlmostEqual(gains(val, None)[0], 1.0)
        self.assertEqual(gains(val, np.array([2]))[0], 2.0)

    def test_heads_learn_a_linear_signal_and_cv_never_trains_on_test_scenes(self):
        rng = np.random.default_rng(0)
        s, k, d = 60, 4, 3
        now, final = rng.normal(size=(s, d)), rng.normal(size=(s, k, d))
        x = features(now, final)
        y = np.stack([final[..., 0]*2, final[..., 1]], -1).astype(np.float32)
        self.assertLess(np.abs(Ridge(1e-6).fit(x.reshape(-1, 2*d), y.reshape(-1, 2)).predict(x.reshape(-1, 2*d))
                               - y.reshape(-1, 2)).max(), 1e-3)
        mlp = MLP(hidden=32, epochs=200).fit(x.reshape(-1, 2*d), y.reshape(-1, 2))
        self.assertLess(np.abs(mlp.predict(x.reshape(-1, 2*d)) - y.reshape(-1, 2)).mean(), .3)
        folds = scene_folds(np.arange(s), 5, rng)
        p_true, p_wm = cross_val_predict('ridge', folds, x, x, y)
        self.assertTrue(np.allclose(p_true, p_wm))
        self.assertLess(np.abs(p_true-y).mean(), .05)

    def test_train_only_fits_on_extra_data(self):
        rng = np.random.default_rng(1)
        s, k, d = 30, 4, 3
        x = features(rng.normal(size=(s, d)), rng.normal(size=(s, k, d)))
        y = np.zeros((s, k, 2), np.float32)  # own labels are useless; extra data carries the signal
        xe = features(rng.normal(size=(200, d)), rng.normal(size=(200, k, d))).reshape(-1, 2*d)
        ye = np.stack([xe[:, d], xe[:, d+1]], -1)
        p_true, _ = cross_val_predict('ridge', [np.ones(s, bool)], x, x, y, (xe, ye), train_only=True)
        self.assertLess(np.abs(p_true[..., 0]-x[..., d]).mean(), .05)

    def test_saved_head_matches_agent_scoring(self):
        import tempfile, torch
        from scripts.progress_cost_eval import save_head
        from assignment.training.planning.agent import progress_scores
        rng = np.random.default_rng(2)
        s, k, d = 40, 5, 4
        now, final = rng.normal(size=(s, d)).astype(np.float32), rng.normal(size=(s, k, d)).astype(np.float32)
        x = features(now, final)
        y = np.stack([final[..., 0]+now[:, None, 1], final[..., 2]], -1).astype(np.float32)
        head = Ridge().fit(x.reshape(-1, 2*d), y.reshape(-1, 2))
        with tempfile.TemporaryDirectory() as tmp:
            save_head(head, f'{tmp}/h.npz')
            with np.load(f'{tmp}/h.npz') as f:
                th = {key: torch.from_numpy(f[key]).float() for key in ('mu', 'sd', 'w', 'ym')}
        got = progress_scores(th, torch.from_numpy(now[0]), torch.from_numpy(final[0])).numpy()
        self.assertTrue(np.allclose(got, head.predict(x[0]), atol=1e-4))

    def test_bootstrap_ci_contains_mean(self):
        x, seeds = np.arange(20, dtype=float), np.repeat(np.arange(5), 4)
        r = bootstrap(x, seeds, n=200)
        self.assertLessEqual(r['lo'], r['mean'])
        self.assertLessEqual(r['mean'], r['hi'])


if __name__ == '__main__':
    unittest.main()
