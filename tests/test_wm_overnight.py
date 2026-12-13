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


if __name__ == '__main__':
    unittest.main()
