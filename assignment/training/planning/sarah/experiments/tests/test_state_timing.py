import unittest
from assignment.training.planning.sarah.experiments.studies.state_timing import transition_step

class TimingSelectionTests(unittest.TestCase):
    def test_short_transient_is_not_a_sustained_transition(self):
        self.assertEqual(transition_step([1,2,2,1,1,2,2,2,2,2],2),5)
    def test_censored_prefix_requires_explicit_permission(self):
        with self.assertRaises(ValueError):transition_step([1,1,2,2],2)
        self.assertEqual(transition_step([1,1,2,2],2,allow_censored=True),2)
        with self.assertRaises(ValueError):transition_step([1,2,1],2,allow_censored=True)

if __name__=='__main__':unittest.main()
