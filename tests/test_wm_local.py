"""Tests for the local-continuation tooling (recovery, scheduling guards, paired statistics).

Not executed by the tooling itself: run manually with
    python -m unittest tests.test_wm_local
"""
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from scripts.wm_experiments import recover
from scripts.wm_experiments.dev_closed_loop import metrics, paired
from scripts.wm_experiments.local import BATCHES, RECOVERY_BATCH
from scripts.wm_experiments.suites import VARIANTS


def report():
    return dict(sources=[], junk_skipped=0, duplicates_identical=[])


class RecoverTests(unittest.TestCase):
    def test_junk_files_are_recognised(self):
        self.assertTrue(recover.is_junk('equal-steps/self/model.pt:Zone.Identifier'))
        self.assertTrue(recover.is_junk('x/.model.pt.abc.tmp'))
        self.assertFalse(recover.is_junk('equal-steps/self/model.pt'))

    def test_zip_prefix_handles_drive_and_export_layouts(self):
        self.assertEqual(str(recover.zip_prefix(['study-01/equal-steps/self/a.pt'])), 'study-01')
        self.assertEqual(str(recover.zip_prefix(['export-manifest.json', 'study/equal-steps/a/b.pt'])), 'study')
        self.assertEqual(str(recover.zip_prefix(['equal-steps/a/b.pt'])), '.')

    def test_zip_parts_merge_and_conflicts_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, payload in (('p1.zip', b'same'), ('p2.zip', b'same'), ('p3.zip', b'different')):
                with zipfile.ZipFile(tmp / name, 'w') as z:
                    z.writestr('study-01/equal-steps/v/file.bin', payload)
                    z.writestr('study-01/equal-steps/v/file.bin:Zone.Identifier', b'junk')
            stage, seen, rep = tmp / 'stage', {}, report()
            stage.mkdir()
            recover.stage_source(tmp / 'p1.zip', stage, seen, rep)
            recover.stage_source(tmp / 'p2.zip', stage, seen, rep)
            self.assertEqual(rep['duplicates_identical'], ['equal-steps/v/file.bin'])
            self.assertEqual(rep['junk_skipped'], 2)
            self.assertFalse((stage / 'equal-steps/v/file.bin:Zone.Identifier').exists())
            with self.assertRaises(SystemExit):
                recover.stage_source(tmp / 'p3.zip', stage, seen, rep)

    def test_unsafe_zip_member_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with zipfile.ZipFile(tmp / 'bad.zip', 'w') as z:
                z.writestr('equal-steps/v/ok.bin', b'x')
                z.writestr('equal-steps/../../escape.bin', b'x')
            (tmp / 'stage').mkdir()
            with self.assertRaises(SystemExit):
                recover.stage_source(tmp / 'bad.zip', tmp / 'stage', {}, report())


class SchedulingTests(unittest.TestCase):
    def test_batches_cover_exactly_the_remaining_variants(self):
        remaining = set(BATCHES['3']) | set(BATCHES['4'])
        done = {'self', 'teacher', 'scheduled-cosine', 'diffusion', 'self-combined-1', 'self-hlinear', 'self-rank'}
        self.assertEqual(remaining | done, set(VARIANTS))
        self.assertFalse(remaining & done)
        self.assertEqual(RECOVERY_BATCH, ['self', 'self-rank'])
        self.assertEqual(len(remaining), 8)


class StatisticsTests(unittest.TestCase):
    def test_paired_bootstrap_and_win_tie_loss(self):
        x = np.array([1, 2, 3, 4, 2, 2], float)
        y = x + np.array([1, 1, 0, -1, 1, 0], float)
        out = paired(x, y)
        self.assertAlmostEqual(out['mean'], 2 / 6)
        self.assertEqual((out['win'], out['tie'], out['loss']), (3, 2, 1))
        self.assertLessEqual(out['lo'], out['mean'])
        self.assertGreaterEqual(out['hi'], out['mean'])

    def test_metrics_report_requested_quantities(self):
        eps = [dict(max_placed=m, success=m == 4, final_count=f, ground_falls=g, agent_s=10.)
               for m, f, g in ((4, 4, 0), (2, 1, 1), (0, 0, 0), (3, 2, 0))]
        m = metrics(eps)
        self.assertAlmostEqual(m['mean_peak_boxes'], 2.25)
        self.assertAlmostEqual(m['full_stack_success'], .25)
        self.assertAlmostEqual(m['reach_ge3'], .5)
        self.assertAlmostEqual(m['ground_fall_episode_freq'], .25)


if __name__ == '__main__':
    unittest.main()
