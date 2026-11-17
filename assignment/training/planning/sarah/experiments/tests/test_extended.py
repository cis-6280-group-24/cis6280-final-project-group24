"""Focused continuation tests; no pretrained artifacts required for unit tests."""
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from assignment.training.planning.sarah.experiments.core.continuation import PolicyContinuation,continuation_seed,encode_frames,evaluate_action_set
from assignment.training.planning.sarah.experiments.core.extended_metrics import aggregate,rank_changes,select_window,window_metrics
from assignment.training.planning.sarah.experiments.core.inference import capture_sampling
from assignment.training.planning.sarah.experiments.tests.test_core import tiny_checkpoints


class WindowMetricTests(unittest.TestCase):
    def test_ties_and_window_selection(self):
        counts=np.ones((2,241),np.int16)
        counts[0,160:]=2
        counts[0,240]=3
        states,candidates=window_metrics(counts,np.zeros_like(counts),counts,1,1,[8,16,24],[2.,1.])
        self.assertFalse(states[0]["informative"])
        self.assertIsNone(states[0]["oracle_agreement_informative"])
        self.assertTrue(states[0]["oracle_agreement"])
        self.assertEqual(states[1]["regret"],1)
        self.assertEqual(states[2]["regret"],2)
        self.assertEqual(states[1]["vs_8s_newly_distinguished_pair_fraction"],1.)
        self.assertEqual(select_window(aggregate(states)),16)
        self.assertEqual(len(candidates),6)

    def test_reversals_separate_from_broken_ties(self):
        changes=rank_changes([1,1,2],[1,2,0])
        self.assertAlmostEqual(changes["newly_distinguished_pair_fraction"],1/3)
        self.assertEqual(changes["strict_reversal_fraction"],1.)
        self.assertIsNone(rank_changes([1,1],[1,1])["rank_correlation"])

    def test_criterion_half_and_no_automatic_extension(self):
        groups=[dict(seconds=8,informative_fraction=.25),
                dict(seconds=16,informative_fraction=.5),
                dict(seconds=24,informative_fraction=.75)]
        self.assertEqual(select_window(groups),16)
        self.assertIsNone(select_window([dict(seconds=24,informative_fraction=.25)]))

    def test_seed_depends_on_state_not_candidate_or_window(self):
        meta=dict(scene=100035,sample_seed=2,step=250)
        self.assertEqual(continuation_seed(meta),continuation_seed(dict(meta,candidate=12,window=24)))
        self.assertNotEqual(continuation_seed(meta),continuation_seed(dict(meta,step=255)))


class ContinuationTests(unittest.TestCase):
    def test_real_baseline_history_and_seed(self):
        import torch
        from assignment.training.planning.agent import LatentPolicyAgent
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            policy,wm=tiny_checkpoints(Path(temp))
            agent=LatentPolicyAgent(policy,"cpu",world_model=wm,generate=2,n_steps=2)
            controller=PolicyContinuation(agent)
            self.assertEqual(controller.context,2)
            previous=np.full(24,.2,np.float32)
            frame=np.random.default_rng(4).integers(0,256,(128,256,3),dtype=np.uint8)
            current=encode_frames(agent,frame[None])[0]
            controller.start([previous],123)
            with capture_sampling(agent) as capture:
                first=controller.step(frame)
            np.testing.assert_array_equal(capture["policy_context"],np.stack([previous,current]))
            controller.start([previous],123)
            second=controller.step(frame)
            np.testing.assert_array_equal(first,second)
            self.assertEqual(agent.queue,[])

    def test_nested_trajectories_context_and_order(self):
        class Sim:
            status="running"
            elapsed_steps=0
            max_steps=1000
            t=0
            x=0.
            calls=0
            def step(self,a):
                self.t+=1;self.x+=float(a[0]);self.calls+=1
        class Snap:
            def __init__(self,sim):self.state=(sim.t,sim.x)
            def restore(self,sim):sim.t,sim.x=self.state
        class Controller:
            context=3
            def __init__(self):self.starts=[]
            def start(self,previous,seed):
                self.starts.append((copy.deepcopy(previous),seed))
                self.rng=np.random.default_rng(seed)
                self.expected_time=80
            def step(self,frame):
                if frame[0]!=self.expected_time:raise AssertionError("shifted continuation frame")
                self.expected_time+=5
                return self.rng.normal(0,.001,(5,25)).astype(np.float32)
        sim=Sim();controller=Controller()
        raw=np.zeros((2,16,5,25),np.float32);raw[1,:,:,0]=.01
        def tower(sim):return (int(sim.t//80+(sim.x>.5)),float(sim.t),np.array([True]))
        with patch('assignment.training.planning.sarah.experiments.core'+".continuation.Snapshot",Snap), \
             patch('assignment.training.planning.sarah.experiments.core'+".continuation.tile",lambda sim:np.array([sim.t,sim.x],np.float32)), \
             patch('assignment.training.planning.sarah.experiments.core'+".continuation.current_tower",tower):
            first=evaluate_action_set(sim,raw,controller,[8,16,24],77,[[0.,0.]],lambda x:x)
            self.assertEqual(sim.calls,2*240)  # One longest trajectory, not three reruns.
            second=evaluate_action_set(sim,raw,controller,[8,16,24],77,[[0.,0.]],lambda x:x,order=[1,0])
        for key in ("actual","counts","heights","retained","continuation_actions"):
            np.testing.assert_array_equal(first[key],second[key])
        np.testing.assert_array_equal(first["actual"][0,:,0],np.arange(5,81,5))
        for previous,seed in controller.starts:
            self.assertEqual(seed,77)
            np.testing.assert_array_equal(np.asarray(previous)[:,0],[70,75])
        self.assertEqual((sim.t,sim.x),(0,0.))
        self.assertEqual(first["counts"].shape,(2,241))
        self.assertEqual(first["continuation_actions"].shape,(2,160,25))

    def test_prefix_observation_reconstruction_matches_baseline(self):
        import torch
        from assignment.training.planning.agent import GoalPlanningAgent
        from assignment.training.planning.sarah.experiments.studies.timing_states import observe_prefix
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            policy,wm=tiny_checkpoints(Path(temp))
            original=GoalPlanningAgent(policy,"cpu",world_model=wm,candidates=2,generate=2,n_steps=2)
            reconstructed=GoalPlanningAgent(policy,"cpu",world_model=wm,candidates=2,generate=2,n_steps=2)
            frames=np.random.default_rng(8).integers(0,256,(4,128,256,3),dtype=np.uint8)
            for agent in (original,reconstructed):agent.reset(frames[-1:],frames[0],seed=44)
            for frame in frames[:2]:
                block=original.step(frame)
                observe_prefix(reconstructed,frame,block)
            for key in ("frames","history","executed"):
                for expected,actual in zip(getattr(original,key),getattr(reconstructed,key)):
                    torch.testing.assert_close(expected,actual,rtol=0,atol=0)
            self.assertEqual(original.index,reconstructed.index)
            reconstructed.generator.set_state(original.generator.get_state())
            np.testing.assert_array_equal(original.step(frames[2]),reconstructed.step(frames[2]))

    def test_window_boundaries_reject_partial_blocks(self):
        sim=SimpleNamespace(status="running",elapsed_steps=0,max_steps=1000)
        with self.assertRaisesRegex(ValueError,"block boundaries"):
            evaluate_action_set(sim,np.zeros((2,16,5,25),np.float32),None,[8,8.1],0,[],lambda x:x)


if __name__=="__main__":
    unittest.main()
