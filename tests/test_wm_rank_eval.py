"""Tests for the selector outcome and rank-correlation helpers of scripts/wm_rank_eval.py."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('wm_rank_eval', ROOT/'scripts'/'wm_rank_eval.py')
wre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wre)


class WmRankEvalTest(unittest.TestCase):
    def setUp(self):
        self.val = dict(cnt0=np.array([1, 2], np.int8), cnt=np.array([[1, 2, 0], [2, 2, 1]], np.int8),
                        phi=np.array([[.1, .2, 0.], [.3, .4, .1]], np.float32))

    def test_outcomes(self):
        rand = wre.outcomes(self.val, None)
        self.assertAlmostEqual(rand['d_cnt'], round(((0 + 1 - 1)/3 + (0 + 0 - 1)/3)/2, 4))
        self.assertAlmostEqual(rand['drop'], round((1/3 + 1/3)/2, 4))
        best = wre.outcomes(self.val, np.array([1, 1]))
        self.assertEqual((best['d_cnt'], best['drop']), (0.5, 0.0))
        self.assertAlmostEqual(best['phi'], 0.3, places=4)

    def test_spearman(self):
        a = np.array([[1., 2, 3], [1, 1, 1]])
        rho, n = wre.spearman_rows(a, np.array([[3., 2, 1], [1, 2, 3]]))
        self.assertEqual((rho, n), (-1.0, 1))  # constant row skipped


if __name__ == '__main__':
    unittest.main()
