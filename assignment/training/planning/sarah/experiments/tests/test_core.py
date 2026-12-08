"""Run with unittest; opt into MuJoCo/rendering using RUN_SIM_TESTS=1."""
import contextlib
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from assignment.training.planning.sarah.experiments.core.inference import capture_sampling, predict, raw_actions
from assignment.training.planning.sarah.experiments.core.metrics import best_set, diagnose, ranking_correlation, scene_summary
from assignment.training.planning.sarah.experiments.core.replay import Snapshot, current_tower, execute_candidates, integration, new_environment, tile


def tiny_checkpoints(root):
    """Random small real models, strictly for software tests, never research evidence."""
    import torch
    from assignment.training.training.jepa import JEPAConfig, StackJEPA, save_model
    from assignment.training.training.policy import PolicyConfig, DFPolicy, save_policy
    torch.manual_seed(123)
    wm=root/"random-world-model.pt"
    policy=root/"random-policy.pt"
    save_model(wm,StackJEPA(JEPAConfig(dim=24,patch=32,context=3,action_smoothed=24)),{"fixture":True})
    model=DFPolicy(PolicyConfig(latent_dim=24,context=2,horizon=3,dim=24,depth=1,heads=3,mlp=48))
    save_policy(policy,model,dict(encoder=str(wm),z_mean=[0.]*24,z_std=[1.]*24,
                                 action_mean=[0.]*125,action_std=[.1]*125,fixture=True))
    return policy,wm


class MetricTests(unittest.TestCase):
    def test_known_ranking_and_regret(self):
        pred=np.array([[[3.]],[[0.]],[[1.]]],np.float32)
        actual=np.array([[[0.]],[[2.]],[[1.]]],np.float32)
        counts=np.array([[1,1,1,1,1,3],[1,1,1,1,1,1],[1,1,1,1,1,2]])
        s,c=diagnose(pred,actual,np.array([0.]),counts,np.zeros_like(counts),1)
        self.assertEqual((s["model_index"],s["goal_oracle_index"],s["task_oracle_index"]),(1,0,0))
        self.assertEqual(s["goal_regret"],4.)
        self.assertEqual(s["task_regret"],2)
        self.assertEqual(s["improving_count"],2)
        self.assertFalse(s["goal_agreement"])
        self.assertEqual(c[0]["maximum_count"],3)

    def test_ties_not_arbitrary_index_errors(self):
        pred=np.array([[[1.]],[[0.]]],np.float32)
        actual=np.zeros_like(pred)
        counts=np.ones((2,6),int)
        s,_=diagnose(pred,actual,np.zeros(1),counts,np.zeros_like(counts),1)
        self.assertTrue(s["goal_agreement"])
        self.assertTrue(s["task_agreement"])
        self.assertEqual(s["goal_oracle_ties"],[0,1])
        self.assertIsNone(s["ranking_correlation"])
        np.testing.assert_array_equal(best_set([1,1+1e-7,2]),[0,1])

    def test_nonnegative_regrets_random(self):
        rng=np.random.default_rng(42)
        for _ in range(50):
            pred,actual=rng.normal(size=(2,4,3,5)).astype(np.float32)
            counts=rng.integers(0,5,(4,16))
            counts[:,0]=2
            s,_=diagnose(pred,actual,np.zeros(5),counts,np.zeros_like(counts),2)
            self.assertGreaterEqual(s["goal_regret"],0)
            self.assertGreaterEqual(s["task_regret"],0)

    def test_scene_weighting(self):
        rows=[dict(scene=1,value=0.)]*10+[dict(scene=2,value=1.)]
        s=scene_summary(rows,"value")
        self.assertEqual(s["mean"],.5)
        self.assertEqual(s["scenes"],2)
        self.assertIsNone(scene_summary(rows[:1],"value")["ci95"])

    def test_degenerate_ranks_and_bad_shapes(self):
        self.assertIsNone(ranking_correlation([1,1],[2,3]))
        self.assertAlmostEqual(ranking_correlation([1,2,3],[3,2,1]),-1)
        with self.assertRaises(ValueError):
            diagnose(np.zeros((2,3,4)),np.zeros((2,2,4)),np.zeros(4),
                     np.zeros((2,16)),np.zeros((2,16)),0)

    def test_baseline_score_reduction_and_predicted_ties(self):
        # Keep the baseline GPU reduction's canonical winner even if a NumPy
        # reduction of the latents would round both candidates to the same value.
        pred=np.zeros((2,1,1),np.float32)
        counts=np.zeros((2,6),int)
        scores=np.array([1e-7,0],np.float32)
        state,_=diagnose(pred,pred,np.zeros(1),counts,counts,0,
                         selected=1,predicted_scores=scores)
        self.assertEqual(state["model_index"],1)
        self.assertEqual(state["model_ties"],[0,1])
        self.assertTrue(state["model_goal_oracle_overlap"])

    def test_action_normalization(self):
        blocks=np.linspace(-5,5,2*3*125,dtype=np.float32).reshape(2,3,125)
        mean=np.linspace(-.1,.1,125,dtype=np.float32)
        std=np.full(125,.4,np.float32)
        raw=raw_actions(blocks,mean,std)
        self.assertEqual(raw.shape,(2,3,5,25))
        self.assertEqual(raw.dtype,np.float32)
        np.testing.assert_array_equal(raw.reshape(2,3,125),np.clip(blocks*std+mean,-1,1))


class AlignmentTests(unittest.TestCase):
    def test_simulator_latents_are_after_each_block(self):
        class Sim:
            status="running"
            elapsed_steps=0
            max_steps=100
            t=0
            def step(self,a):
                self.t+=1
        class Snap:
            def __init__(self,sim):
                self.t=sim.t
            def restore(self,sim):
                sim.t=self.t
        sim=Sim()
        with patch('assignment.training.planning.sarah.experiments.core'+".replay.Snapshot",Snap), \
             patch('assignment.training.planning.sarah.experiments.core'+".replay.tile",lambda sim:np.array([sim.t])), \
             patch('assignment.training.planning.sarah.experiments.core'+".replay.current_tower",lambda sim:(0,0.,np.array([False]))):
            actual,counts,_,_=execute_candidates(sim,np.zeros((2,3,5,25),np.float32),lambda x:x)
        np.testing.assert_array_equal(actual[:,:,0],[[5,10,15],[5,10,15]])
        self.assertEqual(sim.t,0)
        self.assertEqual(counts.shape,(2,16))

    def test_exception_restores_simulator(self):
        class Sim:
            status="running"
            elapsed_steps=0
            max_steps=100
            t=0
            def step(self,a):
                self.t+=1
                raise RuntimeError("intentional simulator failure")
        class Snap:
            def __init__(self,sim):
                self.t=sim.t
            def restore(self,sim):
                sim.t=self.t
        sim=Sim()
        with patch('assignment.training.planning.sarah.experiments.core'+".replay.Snapshot",Snap), \
             patch('assignment.training.planning.sarah.experiments.core'+".replay.current_tower",lambda sim:(0,0.,np.array([False]))):
            with self.assertRaisesRegex(RuntimeError,"intentional"):
                execute_candidates(sim,np.zeros((2,1,5,25),np.float32),lambda x:x)
        self.assertEqual(sim.t,0)

    def test_predict_context_action_alignment(self):
        import torch
        from types import SimpleNamespace
        expected=torch.tensor([[[10.],[20.],[30.],[40.]],[[10.],[20.],[50.],[60.]]])
        class Encoder:
            def action_encoder(self,acts):
                torch.testing.assert_close(acts,expected)
                return acts
            def rollout(self,ctx,acts,h):
                self_outer.assertEqual(tuple(ctx.shape),(2,3,1))
                self_outer.assertEqual(h,2)
                return acts[:,-2:]
        self_outer=self
        agent=SimpleNamespace(device="cpu",encoder=Encoder(),_autocast=contextlib.nullcontext)
        out=predict(agent,np.array([[1.],[2.],[3.]],np.float32),
                    np.array([[10.],[20.]],np.float32),
                    np.array([[[30.],[40.]],[[50.],[60.]]],np.float32))
        np.testing.assert_array_equal(out,expected.numpy()[:,-2:])

    def test_current_tower_not_peak_or_placed(self):
        from types import SimpleNamespace
        row=dict(object_hand_contacts=np.zeros(3,int),object_ground_contacts=np.zeros(3,int),
                 object_table_support=np.array([True,False,False]),
                 object_support=np.zeros((3,3),bool),
                 object_bounds=np.zeros((3,2,3)))
        row["object_bounds"][:,1,2]=[.05,.10,.15]
        row["object_support"][0,1]=True
        sim=SimpleNamespace(config=SimpleNamespace(goal_x=0,goal_y=0,goal_half_width=1),
                            history=[row],placed=3,max_placed=3)
        self.assertEqual(current_tower(sim)[0],2)
        collapsed=copy.deepcopy(row)
        collapsed["object_support"][:]=False
        sim.history.append(collapsed)
        self.assertEqual(current_tower(sim)[0],1)
        # Independent table-rooted objects are not a three-box tower.
        collapsed["object_table_support"][:]=True
        self.assertEqual(current_tower(sim)[0],1)


class ReportingTests(unittest.TestCase):
    def test_failed_verification_excludes_previous_success(self):
        import json
        from assignment.training.planning.sarah.experiments.core.io import write_json
        from assignment.training.planning.sarah.experiments.core.report import report
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            (out/"states").mkdir()
            (out/"states"/"s1.npz").touch()
            write_json(out/"evaluated"/"s1.json",dict(state=dict(id="s1"),candidates=[]))
            write_json(out/"failures"/"s1.json",dict(error="replay mismatch"))
            with patch('assignment.training.planning.sarah.experiments.core'+".report.plots"):
                report(out)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["evaluated"],0)
            self.assertEqual(summary["failed"],["s1"])


class BaselineTests(unittest.TestCase):
    def test_observer_preserves_baseline_and_sampling_is_seeded(self):
        import torch
        from assignment.training.planning.agent import GoalPlanningAgent
        import assignment.training.planning.agent as module
        source=Path(module.__file__).read_bytes()
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            policy,wm=tiny_checkpoints(Path(tmp))
            baseline=GoalPlanningAgent(policy,"cpu",world_model=wm,candidates=3,generate=2,n_steps=2)
            observed=GoalPlanningAgent(policy,"cpu",world_model=wm,candidates=3,generate=2,n_steps=2)
            frames=np.random.default_rng(2).integers(0,256,(4,128,256,3),dtype=np.uint8)
            for agent in (baseline,observed):
                agent.reset(frames[-1:],frames[0],seed=88)
            for frame in frames[:3]:
                expected=baseline.step(frame)
                gen_state=observed.generator.get_state()
                with capture_sampling(observed) as sample:
                    actual=observed.step(frame)
                np.testing.assert_array_equal(actual,expected)
                np.testing.assert_array_equal(baseline.last_distance.numpy(),observed.last_distance.numpy())
                # Same policy context + same generator bytes must yield same proposals.
                gen=torch.Generator("cpu")
                gen.set_state(gen_state)
                z=torch.from_numpy(sample["policy_context"])[None].expand(3,-1,-1)
                repeated=observed.policy.sample(z,2,2,0,gen).numpy()
                np.testing.assert_array_equal(sample["chunks"],repeated)
                context=np.stack([z.numpy() for z in observed.frames])
                past=observed.executed[-len(context):-1] if len(context)>1 else []
                past=np.stack([x.numpy() for x in past]) if past else np.empty((0,125),np.float32)
                predicted=predict(observed,context,past,sample["chunks"])
                distances=((predicted[:,-1]-observed.goals[observed.index].numpy())**2).sum(-1)
                np.testing.assert_allclose(distances,observed.last_distance.numpy(),rtol=1e-5)
            self.assertEqual(Path(module.__file__).read_bytes(),source)


@unittest.skipUnless(os.environ.get("RUN_SIM_TESTS")=="1","Set RUN_SIM_TESTS=1 for MuJoCo/EGL tests")
class SimulatorTests(unittest.TestCase):
    def test_snapshot_history_replay_and_candidate_order(self):
        env=new_environment(100038,dict(target_count=4,horizon=300,terminate_on_ground=False))
        try:
            sim=env.env
            for _ in range(35):
                env.step(np.zeros(25,np.float32))
            frame=tile(sim)
            snap=Snapshot(sim)
            state=integration(sim)
            history=copy.deepcopy(list(sim.history))
            # More than 31 control steps exercises history deque eviction.
            raw=np.zeros((2,7,5,25),np.float32)
            raw[1,:,:,0]=.2
            encode=lambda x:x.astype(np.float32).mean((1,2))
            a=execute_candidates(sim,raw,encode)
            b=execute_candidates(sim,raw,encode,[1,0])
            for x,y in zip(a,b):
                np.testing.assert_array_equal(x,y)
            np.testing.assert_array_equal(frame,tile(sim))
            np.testing.assert_array_equal(state,integration(sim))
            self.assertEqual(len(history),len(sim.history))
            for before,after in zip(history,sim.history):
                for key in before:
                    np.testing.assert_array_equal(before[key],after[key])
            sim.step(np.zeros(25,np.float32))
            snap.restore(sim)
            np.testing.assert_array_equal(frame,tile(sim))
        finally:
            env.close()


if __name__=="__main__":
    unittest.main()
