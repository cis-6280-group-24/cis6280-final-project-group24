"""Overnight orchestration regression tests. Authored only; not executed."""
import unittest
from unittest.mock import patch

from scripts.wm_experiments.overnight import paired, select, convincing, CHOICES


def episodes(values, agent=1):
    return {(0, 100000 + i): dict(max_placed=v, success=v == 4, final_count=v,
                                ground_falls=0, agent_s=agent) for i, v in enumerate(values)}


class OvernightRuleTests(unittest.TestCase):
    def cohorts(self):
        dev = {n: episodes([2] * 64) for n in CHOICES}
        confirm = {n: {(s, scene + 1000): e for (s, scene), e in episodes([2] * 64).items()}
                   for n in CHOICES}
        return dev, confirm

    def test_paired_counts_and_direction(self):
        result = paired(episodes([3, 2, 1]), episodes([2, 2, 2]))
        self.assertEqual(result['delta'], 0)
        self.assertEqual((result['wins'], result['ties'], result['losses']), (1, 1, 1))

    def test_equal_results_prefer_policy(self):
        dev, confirm = self.cohorts()
        result = select(dev, confirm, dev['policy'], confirm['policy'])
        self.assertEqual(result['chosen'], 'policy')

    def test_teacher_must_improve_both_subsets(self):
        dev, confirm = self.cohorts()
        for e in confirm['sequential_teacher'].values():
            e['max_placed'] = 4
        self.assertFalse(convincing('sequential_teacher', 'sequential_released', dev, confirm)[0])

    def test_teacher_selected_when_convincing_and_affordable(self):
        dev, confirm = self.cohorts()
        for cohort in (dev, confirm):
            for e in cohort['policy'].values():
                e['max_placed'] = 1
            for e in cohort['sequential_released'].values():
                e['max_placed'] = 3
            for e in cohort['sequential_teacher'].values():
                e['max_placed'] = 4
        result = select(dev, confirm, dev['original_released'], confirm['original_released'])
        self.assertEqual(result['chosen'], 'sequential_teacher')

    def test_compute_excludes_teacher(self):
        dev, confirm = self.cohorts()
        for cohort in (dev, confirm):
            for e in cohort['policy'].values():
                e['max_placed'] = 1
            for e in cohort['sequential_released'].values():
                e['max_placed'] = 3
            for e in cohort['sequential_teacher'].values():
                e['max_placed'], e['agent_s'] = 4, 3.01
        result = select(dev, confirm, dev['original_released'], confirm['original_released'])
        self.assertNotIn('sequential_teacher', result['eligible'])
        self.assertEqual(result['chosen'], 'sequential_released')

    def test_unmatched_episode_sets_are_rejected(self):
        with self.assertRaises(AssertionError):
            paired(episodes([1, 2]), episodes([1]))

    def test_no_eligible_choice_stops(self):
        dev, confirm = self.cohorts()
        base1 = episodes([1] * 64, agent=.1)
        base2 = {(s, scene + 1000): e for (s, scene), e in base1.items()}
        with self.assertRaises(RuntimeError):
            select(dev, confirm, base1, base2)



class ProvenanceRecoveryTests(unittest.TestCase):
    def test_recovery_requires_log_receipt_and_matching_summary(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.wm_experiments.overnight import recover_launch_source
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / 'result.json'
            report = dict(sample_seed=0, code='abc', policy='/policy',
                          config={'generate': 16}, summary={'episodes': 300, 'mean_max_placed': 2.3})
            report_path.write_text(json.dumps(report))
            first = root / 'launches/first'
            second = root / 'launches/second'
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            rec = dict(pending_sample_seeds=[0, 2, 3], git=dict(commit='abc', dirty=False),
                       command=['python', '--out-dir', str(root), '--sample-seeds', '0', '2', '3'],
                       started='2020-01-01T00:00:00+00:00',
                       timing_signature=dict(gpu_uuids=['gpu'], gpu_count=1), workers=10,
                       artifacts={'world_model': {'sha256': 'hash'}})
            (first / 'launch.json').write_text(json.dumps(rec))
            receipt = dict(started='2020-01-02T00:00:00+00:00',
                           completed_before={'0': str(report_path)})
            (second / 'launch.json').write_text(json.dumps(receipt))
            self.assertIsNone(recover_launch_source(root, report_path, report))
            row = dict(sample_seed=0, policy='/policy', config=report['config'], **report['summary'])
            (first / 'stdout.log').write_text(json.dumps(row))
            source = recover_launch_source(root, report_path, report)
            self.assertEqual(source['sha256']['world_model'], 'hash')
            self.assertEqual(source['workers'], 10)
            row['mean_max_placed'] = 2.4
            (first / 'stdout.log').write_text(json.dumps(row))
            self.assertIsNone(recover_launch_source(root, report_path, report))
            (first / 'stdout.log').write_text(json.dumps(dict(row, mean_max_placed=2.3)))
            (second / 'launch.json').write_text(json.dumps(dict(receipt, completed_before={})))
            self.assertIsNone(recover_launch_source(root, report_path, report))

    def test_protocol_repair_preserves_original_and_rejects_scientific_changes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.wm_experiments.overnight import pin_protocol, read
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'protocol.json'
            original = dict(orchestrator_commit='old', pins={'teacher': 'hash'}, workers=10)
            pin_protocol(path, original)
            pin_protocol(path, dict(original, orchestrator_commit='fixed'))
            self.assertEqual(read(path), original)
            with self.assertRaises(RuntimeError):
                pin_protocol(path, dict(original, workers=8))


if __name__ == '__main__':
    unittest.main()
