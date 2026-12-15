"""Final-evaluation workflow on synthetic evaluator reports (no simulator, GPU or checkpoints)."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.final_evaluation import aggregate as A
from scripts.final_evaluation import configs as C
from scripts.final_evaluation import hardware as H
from scripts.final_evaluation import launch as L
from scripts.final_evaluation import reports as R

ROOT = Path(__file__).resolve().parents[1]
SCENES = R.official_scene_seeds(ROOT)
GPU_5090 = dict(gpu_names=['NVIDIA GeForce RTX 5090'], gpu_uuids=['GPU-5090'], gpu_count=1, host='a')
GPU_96 = dict(gpu_names=['NVIDIA RTX PRO 6000'], gpu_uuids=['GPU-96'], gpu_count=1, host='b')
HASHES = {k: dict(sha256=v[1]) for k, v in C.ARTIFACTS.items()}


def fake_paths(tmp):
    return {k: Path(tmp) / Path(rel) for k, (rel, _) in C.ARTIFACTS.items()}


def fake_report(cfg, paths, sample_seed, placed=2, agent_s=10.0, scenes=SCENES):
    episodes = [dict(scene_seed=s, success=placed >= 4, steps=1795, max_placed=placed, agent_s=agent_s, seconds=100.,
                     grasp_steps=1, lifted_steps=5, ground_falls=0) for s in scenes]
    return dict(code='044c227ac1630b6e886dcd922f2778ec2381b54a', kind=cfg.kind, policy=str(paths[cfg.policy]),
                world_model=str(paths['world_model']), config=cfg.agent, split='val',
                goals=str(paths['goals']) if cfg.uses_goals else None, sample_seed=sample_seed,
                seeds=[scenes[0], scenes[-1]], task=dict(C.OFFICIAL_TASK),
                summary=dict(episodes=len(episodes), mean_max_placed=float(placed)), wall_s=1., episodes=episodes)


def write(cfg_dir, report, workers=8, gpu=GPU_5090, artifacts=HASHES):
    """A report plus the launch record launch.py would have written for it."""
    cfg_dir.mkdir(parents=True, exist_ok=True)
    name = f"{cfg_dir.name}.sample{report['sample_seed']}.json"
    (cfg_dir / name).write_text(json.dumps(report))
    launch = cfg_dir / 'launches' / f'run{report["sample_seed"]}'
    launch.mkdir(parents=True, exist_ok=True)
    (launch / 'launch.json').write_text(json.dumps(dict(
        workers=workers, timing_signature=dict(gpu, workers=workers), artifacts=artifacts,
        new_reports={str(report['sample_seed']): str(cfg_dir / name)})))


def aggregate(root):
    rows = [A.collect(c, root / c.name, SCENES, 'local') for c in C.CONFIGS if (root / c.name).is_dir()]
    A.add_compute(rows)
    return {r['configuration']: r for r in rows}


class FinalEvaluation(unittest.TestCase):
    def test_official_scene_list(self):
        self.assertEqual(len(SCENES), 300)
        self.assertEqual(SCENES[0], 100035)  # first scene of the released goals and of PR #7's B300
        self.assertEqual(SCENES[-1], 103240)

    def test_registry(self):
        self.assertEqual([c.name for c in C.resolve(['required'])], ['official_planner', 's4a_policy', 's4a_goal16'])
        b, c = C.BY_NAME['s4a_policy'], C.BY_NAME['s4a_goal16']
        # Experiment A control: C differs from B only by world-model ranking.
        self.assertEqual({k: v for k, v in c.agent.items() if k not in ('candidates', 'tau')}, b.agent)
        self.assertEqual(b.agent, {"generate": 16, "execute": 1, "noise_scale": 0.5})  # PR #7's exact config
        self.assertEqual(C.BY_NAME['official_planner'].agent, {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25})
        self.assertTrue(all(cfg.timing_compared for cfg in C.CONFIGS))
        with self.assertRaises(SystemExit):
            C.resolve(['nope'])

    def test_command_has_official_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = fake_paths(tmp)
            cmd = L.build_command(C.BY_NAME['s4a_goal16'], 'python', paths, [0, 2, 3], '0', 8, Path(tmp) / 'out')
            s = ' '.join(cmd)
            for part in ('--scenes 300', '--sample-seeds 0 2 3', '--target-count 4', '--horizon 1795',
                         '--kind goal', '--gpus 0', '--workers 8'):
                self.assertIn(part, s)
            self.assertEqual(json.loads(cmd[cmd.index('--configs') + 1]), C.BY_NAME['s4a_goal16'].agent)
            self.assertNotIn('--goals', L.build_command(C.BY_NAME['s4a_policy'], 'python', paths, [2], '0', 8, Path(tmp)))

    def test_resume_detects_completed_seeds_and_refuses_foreign_or_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, cfg = fake_paths(tmp), C.BY_NAME['s4a_goal16']
            d = Path(tmp) / cfg.name
            write(d, fake_report(cfg, paths, 0))
            self.assertEqual(set(L.existing_results(cfg, d, paths)), {0})
            (d / 'cut.json').write_text('{"episodes": [')
            with self.assertRaises(SystemExit):
                L.existing_results(cfg, d, paths)
            (d / 'cut.json').unlink()
            (d / 'foreign.json').write_text(json.dumps(fake_report(C.BY_NAME['s4a_elite32'], paths, 2)))
            with self.assertRaises(SystemExit):
                L.existing_results(cfg, d, paths)

    def test_protocol_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, cfg = fake_paths(tmp), C.BY_NAME['s4a_policy']
            self.assertEqual(R.protocol_problems(fake_report(cfg, paths, 0), SCENES), [])
            self.assertTrue(R.protocol_problems(fake_report(cfg, paths, 0, scenes=SCENES[:299] + [SCENES[0]]), SCENES))
            bad = fake_report(cfg, paths, 1)
            bad['task'] = dict(bad['task'], horizon=500)
            self.assertEqual(len(R.protocol_problems(bad, SCENES)), 2)

    def test_points(self):
        self.assertEqual(A.performance_points(1.41), 10)
        self.assertEqual(A.performance_points(2.73), 20)
        self.assertEqual(A.performance_points(0.0), 0)
        self.assertEqual(A.performance_points(1.46), 11)  # 10.5 rounds up

    def test_compute_ratio_uses_official_planner_on_same_gpu_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, root = fake_paths(tmp), Path(tmp) / 'results'
            runs = [('official_planner', 1, 10., (0, 2, 3), GPU_5090, 8),
                    ('s4a_goal16', 3, 12., (0, 2, 3), GPU_5090, 8),      # valid: 1.2x
                    ('s4a_noise_mppi', 3, 40., (0, 2, 3), GPU_5090, 8),  # valid but 4x: ineligible
                    ('s4a_policy', 3, 2., (0, 2, 3), GPU_96, 8),         # other GPU: unavailable
                    ('s4a_sequential16', 3, 12., (0, 2, 3), GPU_5090, 12),  # other worker count: unavailable
                    ('s4a_elite32', 3, 20., (0, 2), GPU_5090, 8)]        # incomplete
            for name, placed, agent_s, seeds, gpu, workers in runs:
                for s in seeds:
                    write(root / name, fake_report(C.BY_NAME[name], paths, s, placed, agent_s), workers, gpu)
            by = aggregate(root)
            self.assertEqual(by['s4a_goal16']['status'], 'official')
            self.assertAlmostEqual(by['s4a_goal16']['compute_ratio'], 1.2)
            self.assertEqual(by['s4a_goal16']['performance_points'], 20)
            self.assertFalse(by['s4a_noise_mppi']['within_3x'])
            self.assertIsNone(by['s4a_noise_mppi']['performance_points'])
            for name in ('s4a_policy', 's4a_sequential16'):
                self.assertIsNone(by[name]['compute_ratio'])
                self.assertTrue(by[name]['compute_basis'].startswith('unavailable'))
                self.assertIsNone(by[name]['within_3x'])
                self.assertIsNone(by[name]['performance_points'])
            self.assertEqual(by['s4a_elite32']['status'], 'INCOMPLETE')
            self.assertEqual(by['s4a_elite32']['missing_sample_seeds'], [3])
            self.assertIsNone(by['s4a_elite32']['performance_points'])

    def test_no_baseline_means_no_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, root = fake_paths(tmp), Path(tmp) / 'results'
            for s in (0, 2, 3):
                write(root / 's4a_goal16', fake_report(C.BY_NAME['s4a_goal16'], paths, s, 3, 12.))
            by = aggregate(root)
            self.assertIsNone(by['s4a_goal16']['compute_ratio'])
            self.assertIsNone(by['s4a_goal16']['performance_points'])

    def test_mixed_timing_sources_are_not_pooled(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, root = fake_paths(tmp), Path(tmp) / 'results'
            for s in (0, 2, 3):
                write(root / 'official_planner', fake_report(C.BY_NAME['official_planner'], paths, s, 1, 10.))
            write(root / 's4a_policy', fake_report(C.BY_NAME['s4a_policy'], paths, 0, 3, 2.), 8, GPU_96)
            for s in (2, 3):
                write(root / 's4a_policy', fake_report(C.BY_NAME['s4a_policy'], paths, s, 3, 2.))
            by = aggregate(root)
            self.assertEqual(by['s4a_policy']['status'], 'official')
            self.assertIsNone(by['s4a_policy']['mean_agent_s'])
            self.assertIsNone(by['s4a_policy']['compute_ratio'])
            self.assertEqual(len(by['s4a_policy']['timing_breakdown']), 2)

    def test_wrong_or_missing_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, root = fake_paths(tmp), Path(tmp) / 'results'
            wrong = dict(HASHES, s4a_policy=dict(sha256='0' * 64))
            for s in (0, 2, 3):
                write(root / 's4a_policy', fake_report(C.BY_NAME['s4a_policy'], paths, s), artifacts=wrong)
                write(root / 's4a_goal16', fake_report(C.BY_NAME['s4a_goal16'], paths, s), artifacts={})
            by = aggregate(root)
            self.assertEqual(by['s4a_policy']['status'], 'INVALID')
            self.assertEqual(by['s4a_goal16']['status'], 'UNVERIFIED')

    def test_worker_recommendation_is_bounded(self):
        snap = dict(cpu=dict(usable_cores=16), memory=dict(available_gib=30.),
                    gpus=[dict(index=0, memory_free_gib=28.)])
        w, limits = H.recommend_workers(C.GOAL_KINDS, [0], snap)
        self.assertEqual(w, min(v for v in limits.values() if isinstance(v, int)))
        self.assertEqual(limits['cpu'], 15)
        self.assertEqual(limits['ram'], int((30 - H.RAM_RESERVE_GIB) // 3.0))


if __name__ == '__main__':
    unittest.main()
