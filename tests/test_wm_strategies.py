"""CPU tests for the world-model training strategies (tiny model, synthetic shards, no checkpoints)."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from assignment.training.training import evaluate_wm_strategies, train_wm_strategies
from assignment.training.training.finetune_onpolicy import freeze_for_training, ranking_metrics, rollout
from assignment.training.training.jepa import (
    JEPAConfig, StackJEPA, load_model, save_model, with_noise_conditioning,
)
from assignment.training.training.wm_strategies import (
    diffusion_forcing, diffusion_forcing_full, mixed_rollout, sample_levels, schedule_value, scheduled_sampling, self_forcing,
    strategy_loss, teacher_forcing,
)

C, D, A, H, B = 3, 48, 6, 5, 4
IMAGE = (16, 32)
TRAINABLE = ('predictor.', 'pred_proj.', 'action_encoder.', 'noise_embed.', 'target_in.', 'target_embed.')


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = JEPAConfig(method='smwm', context=C, image=IMAGE, patch=8, dim=D, action_dim=A, action_smoothed=8,
                     sigreg_proj=8, inverse_hidden=8)
    model = StackJEPA(cfg)
    for block in model.predictor.blocks:  # AdaLN-zero gates start at 0 (identity blocks); open them
        torch.nn.init.normal_(block.ada[-1].weight, std=.05)
        torch.nn.init.normal_(block.ada[-1].bias, std=.5)
    for m in model.modules():  # non-trivial BatchNorm statistics, as in a trained model
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(0, .1)
            m.running_var.uniform_(.5, 2)
    return model.eval()


def batch(seed=1, h=H):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, C, D, generator=g), torch.randn(B, C - 1 + h, A, generator=g),
            torch.randn(B, h, D, generator=g))


def close(a, b, tol=1e-5):
    return torch.allclose(a, b, atol=tol, rtol=tol)


class ScheduleTest(unittest.TestCase):
    def test_linear_and_cosine_ramps(self):
        self.assertEqual(schedule_value(0, 100, 'linear'), 0.)
        self.assertAlmostEqual(schedule_value(50, 100, 'linear'), .5)
        self.assertEqual(schedule_value(100, 100, 'linear'), 1.)
        self.assertAlmostEqual(schedule_value(50, 100, 'cosine'), .5)
        self.assertLess(schedule_value(25, 100, 'cosine'), schedule_value(25, 100, 'linear'))
        self.assertGreater(schedule_value(75, 100, 'cosine'), schedule_value(75, 100, 'linear'))

    def test_sigmoid_hits_endpoints_and_is_monotone(self):
        values = [schedule_value(s, 100, 'sigmoid') for s in range(101)]
        self.assertAlmostEqual(values[0], 0.)
        self.assertAlmostEqual(values[50], .5)
        self.assertAlmostEqual(values[-1], 1.)
        self.assertTrue(all(b >= a for a, b in zip(values, values[1:])))

    def test_window_bounds_and_constant(self):
        kw = dict(start=.2, end=.6, initial=.1, final=.9)
        self.assertAlmostEqual(schedule_value(10, 100, 'linear', **kw), .1)
        self.assertAlmostEqual(schedule_value(40, 100, 'linear', **kw), .5)
        self.assertAlmostEqual(schedule_value(90, 100, 'cosine', **kw), .9)
        self.assertEqual(schedule_value(0, 100, 'constant', final=.3), .3)
        self.assertEqual(schedule_value(99, 100, 'constant', initial=.9, final=.3), .3)
        self.assertAlmostEqual(schedule_value(50, 100, 'linear', initial=1., final=.2), .6)  # decreasing
        with self.assertRaises(ValueError):
            schedule_value(0, 100, 'linear', final=1.5)
        with self.assertRaises(ValueError):
            schedule_value(0, 100, 'exponential')
        with self.assertRaises(ValueError):
            schedule_value(0, 100, 'linear', start=.5, end=.5)


class StrategyTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.ctx, self.acts, self.tgt = batch()

    def run_mixed(self, use_pred, **kw):
        return mixed_rollout(self.model, self.ctx, self.acts, self.tgt, use_pred, **kw)

    def test_teacher_forcing_equals_ground_truth_rollout(self):
        tf = teacher_forcing(self.model, self.ctx, self.acts, self.tgt)
        self.assertEqual(tf.shape, (H,))
        self.assertTrue(close(tf, self.run_mixed(torch.zeros(B, H, dtype=torch.bool))))

    def test_self_forcing_reuses_finetune_rollout(self):
        sf = self_forcing(self.model, self.ctx, self.acts, self.tgt)
        ref = (rollout(self.model, self.ctx, self.acts, H, grad=True) - self.tgt).square().mean(-1).mean(0)
        self.assertTrue(torch.equal(sf, ref))
        self.assertTrue(close(sf, self.run_mixed(torch.ones(B, H, dtype=torch.bool))))

    def test_scheduled_sampling_endpoints_and_mixture(self):
        args = (self.model, self.ctx, self.acts, self.tgt)
        self.assertTrue(close(scheduled_sampling(*args, 0.), teacher_forcing(*args)))
        self.assertTrue(close(scheduled_sampling(*args, 1.), self_forcing(*args)))
        mixed = scheduled_sampling(*args, .5, torch.Generator().manual_seed(3))
        mask = torch.rand(B, H, generator=torch.Generator().manual_seed(3)) < .5
        self.assertTrue(0 < mask.sum() < mask.numel())
        self.assertTrue(close(mixed, self.run_mixed(mask)))

    def test_constant_mixture_feeds_back_about_half(self):
        calls = []
        orig = torch.where

        def spy(cond, *a):
            calls.append(cond)
            return orig(cond, *a)
        torch.where = spy
        try:
            scheduled_sampling(self.model, self.ctx, self.acts, self.tgt, schedule_value(0, 10, 'constant', final=.5),
                               torch.Generator().manual_seed(0))
        finally:
            torch.where = orig
        used = torch.cat([c.flatten() for c in calls]).float().mean()
        self.assertTrue(0 < float(used) < 1)

    def test_conditioning_sources_differ(self):
        """Teacher forcing conditions later steps on ground truth; self-forcing never does."""
        tgt2 = self.tgt.clone()
        tgt2[:, 1] += torch.randn(B, D, generator=torch.Generator().manual_seed(5))  # (a constant shift
        # along all dims would be invisible: the predictor's LayerNorms remove it)
        args = (self.model, self.ctx, self.acts)
        tf, tf2 = teacher_forcing(*args, self.tgt), teacher_forcing(*args, tgt2)
        sf, sf2 = self_forcing(*args, self.tgt), self_forcing(*args, tgt2)
        self.assertTrue(close(tf[:1], tf2[:1]) and not close(tf[2:], tf2[2:]))
        self.assertTrue(close(sf[[0, 2, 3, 4]], sf2[[0, 2, 3, 4]]) and not close(sf[1], sf2[1]))

    def test_detach_stops_gradient_through_fed_back_predictions(self):
        ctx = self.ctx.clone().requires_grad_()
        loss = mixed_rollout(self.model, ctx, self.acts, self.tgt, torch.ones(B, H, dtype=torch.bool))[-1]
        self.assertGreater(float(torch.autograd.grad(loss, ctx)[0].abs().sum()), 0)
        loss = mixed_rollout(self.model, ctx, self.acts, self.tgt, torch.ones(B, H, dtype=torch.bool),
                             detach=True)[-1]
        grad = torch.autograd.grad(loss, ctx, allow_unused=True)[0]
        self.assertTrue(grad is None or float(grad.abs().sum()) == 0)

    def test_shape_checks(self):
        with self.assertRaises(ValueError):
            teacher_forcing(self.model, self.ctx[:, 1:], self.acts, self.tgt)
        with self.assertRaises(ValueError):
            self_forcing(self.model, self.ctx, self.acts[:, 1:], self.tgt)
        with self.assertRaises(ValueError):
            strategy_loss('beam', self.model, self.ctx, self.acts, self.tgt)


class DiffusionForcingTest(unittest.TestCase):
    def setUp(self):
        self.base = tiny_model()
        self.mean, self.std = torch.randn(D) * .1, torch.rand(D) + .5
        self.model = with_noise_conditioning(self.base, self.mean, self.std, pred_level=.3).eval()
        self.ctx, self.acts, self.tgt = batch()

    def test_requires_noise_conditioning(self):
        with self.assertRaises(ValueError):
            diffusion_forcing(self.base, self.ctx, self.acts, self.tgt)

    def test_fresh_noise_embedding_preserves_the_baseline(self):
        act_emb = self.base.action_encoder(self.acts)
        with torch.no_grad():
            self.assertTrue(close(self.model.rollout(self.ctx, act_emb, H), self.base.rollout(self.ctx, act_emb, H)))

    def test_zero_noise_equals_teacher_forcing(self):
        df = diffusion_forcing(self.model, self.ctx, self.acts, self.tgt, torch.Generator().manual_seed(0),
                               max_level=0.)
        self.assertTrue(close(df, teacher_forcing(self.base, self.ctx, self.acts, self.tgt)))

    def test_noise_changes_the_loss(self):
        df = diffusion_forcing(self.model, self.ctx, self.acts, self.tgt, torch.Generator().manual_seed(0))
        self.assertFalse(close(df, teacher_forcing(self.base, self.ctx, self.acts, self.tgt)))

    def test_add_noise_endpoints(self):
        z, eps = torch.randn(B, C, D), torch.randn(B, C, D)
        self.assertTrue(close(self.model.add_noise(z, torch.zeros(B, C), eps), z))
        self.assertTrue(close(self.model.add_noise(z, torch.ones(B, C), eps), self.mean + self.std * eps))

    def test_levels_are_independent_per_token(self):
        k = sample_levels((64, 18), 'cpu', torch.Generator().manual_seed(0), max_level=.8)
        self.assertTrue(float(k.min()) >= 0 and float(k.max()) <= .8)
        self.assertGreater(float(k.std(1).min()), 0)  # varies along time within every sequence
        k = sample_levels((64, 18), 'cpu', torch.Generator().manual_seed(0), clean_prob=.5)
        self.assertTrue(.3 < float((k == 0).float().mean()) < .7)

    def test_level_conditioning_is_used_after_training(self):
        torch.nn.init.normal_(self.model.noise_embed[-1].weight)
        act_emb = self.model.action_encoder(self.acts[:, :C])
        clean = self.model.predict(self.ctx, act_emb)
        noisy = self.model.predict(self.ctx, act_emb, torch.full((B, C), .5))
        self.assertFalse(close(clean, noisy))
        self.assertTrue(close(clean, self.model.predict(self.ctx, act_emb, torch.zeros(B, C))))

    def test_rollout_tags_predicted_tokens(self):
        seen, predict = [], self.model.predict

        def spy(emb, act_emb, level=None):
            seen.append(level[0].tolist())
            return predict(emb, act_emb, level)
        self.model.predict = spy
        with torch.no_grad():
            self.model.rollout(self.ctx, self.model.action_encoder(self.acts), 4)
            rollout(self.model, self.ctx, self.acts[:, :C + 3], 4)
        expect = [[0, 0, 0], [0, 0, .3], [0, .3, .3], [.3, .3, .3]]
        for got in (seen[:4], seen[4:]):
            self.assertTrue(np.allclose(got, expect))


class FullDiffusionForcingTest(unittest.TestCase):
    def setUp(self):
        self.base = tiny_model()
        self.mean, self.std = torch.randn(D) * .1, torch.rand(D) + .5
        self.model = with_noise_conditioning(self.base, self.mean, self.std, target=True, sample_steps=4).eval()
        self.ctx, self.acts, self.tgt = batch()

    def open_target_inputs(self):
        torch.nn.init.normal_(self.model.target_in.weight, std=.2)
        torch.nn.init.normal_(self.model.target_embed[-1].weight, std=.2)
        torch.nn.init.normal_(self.model.noise_embed[-1].weight, std=.2)

    def test_requires_target_conditioning(self):
        simplified = with_noise_conditioning(self.base, self.mean, self.std)
        with self.assertRaises(ValueError):
            diffusion_forcing_full(simplified, self.ctx, self.acts, self.tgt)
        with self.assertRaises(ValueError):
            StackJEPA(JEPAConfig(**dict(asdict(self.base.cfg), noise_target=True)))

    def test_fresh_model_rolls_out_like_the_baseline(self):
        act_emb = self.base.action_encoder(self.acts)
        with torch.no_grad():
            self.assertTrue(close(self.model.rollout(self.ctx, act_emb, H), self.base.rollout(self.ctx, act_emb, H)))

    def test_sampler_conditions_on_known_tokens_and_a_decreasing_level(self):
        self.open_target_inputs()
        calls, predict = [], self.model.predict

        def spy(emb, act_emb, level=None, target=None, target_level=None):
            calls.append((emb.clone(), target.clone(), target_level.clone()))
            return predict(emb, act_emb, level, target, target_level)
        self.model.predict = spy
        with torch.no_grad():
            out = self.model.next_latent(self.ctx, self.model.action_encoder(self.acts[:, :C]))
        self.assertEqual(out.shape, (B, 1, D))
        self.assertEqual(len(calls), 4)
        self.assertTrue(np.allclose([float(c[2][0, -1]) for c in calls], [1., .75, .5, .25]))
        for emb, target, level in calls:
            self.assertTrue(torch.equal(target[:, :-1], emb[:, 1:]))  # earlier positions see their true successor
            self.assertTrue(torch.equal(level[:, :-1], torch.zeros(B, C - 1)))
        self.assertTrue(close(calls[0][1][:, -1], self.mean.expand(B, -1)))  # deterministic start at the mean
        with torch.no_grad():
            again = self.model.next_latent(self.ctx, self.model.action_encoder(self.acts[:, :C]))
        self.assertTrue(torch.equal(out, again))

    def test_loss_uses_noisy_targets_and_trains_target_inputs(self):
        self.open_target_inputs()
        freeze_for_training(self.model)
        per = diffusion_forcing_full(self.model, self.ctx, self.acts, self.tgt, torch.Generator().manual_seed(0))
        self.assertEqual(per.shape, (H,))
        per.mean().backward()
        self.assertGreater(float(self.model.target_in.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.model.target_embed[-1].weight.grad.abs().sum()), 0)
        self.assertIsNone(self.model.encoder.blocks[0].qkv.weight.grad)

    def test_checkpoint_round_trip(self):
        self.open_target_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            save_model(Path(tmp) / 'f.pt', self.model, {})
            loaded, _ = load_model(Path(tmp) / 'f.pt')
        act_emb = self.model.action_encoder(self.acts)
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded.rollout(self.ctx, act_emb, 3), self.model.rollout(self.ctx, act_emb, 3)))
        self.assertEqual((loaded.cfg.noise_target, loaded.cfg.noise_sample_steps), (True, 4))


class ModelTest(unittest.TestCase):
    def test_checkpoints_round_trip_and_old_configs_load(self):
        model = with_noise_conditioning(tiny_model(), torch.zeros(D), torch.ones(D), .2)
        torch.nn.init.normal_(model.noise_embed[-1].weight)
        ctx, acts, _ = batch()
        with tempfile.TemporaryDirectory() as tmp:
            save_model(Path(tmp) / 'df.pt', model, dict(step=1))
            loaded, info = load_model(Path(tmp) / 'df.pt')
            self.assertEqual(info, dict(step=1))
            self.assertEqual(loaded.cfg.noise_pred_level, .2)
            act_emb = model.action_encoder(acts)
            with torch.no_grad():
                self.assertTrue(close(loaded.rollout(ctx, act_emb, 3), model.eval().rollout(ctx, act_emb, 3)))
            base = tiny_model()
            cfg = asdict(base.cfg)
            del cfg['noise_cond'], cfg['noise_pred_level']  # a checkpoint written before this change
            torch.save(dict(state_dict=base.state_dict(), config=cfg, info={}), Path(tmp) / 'old.pt')
            old, _ = load_model(Path(tmp) / 'old.pt')
            self.assertFalse(old.cfg.noise_cond)
            self.assertFalse(hasattr(old, 'noise_embed'))

    def test_only_predictor_side_is_trained(self):
        for name in ('teacher', 'self', 'scheduled', 'diffusion', 'diffusion-full'):
            with self.subTest(strategy=name):
                model = tiny_model()
                if name.startswith('diffusion'):
                    model = with_noise_conditioning(model, torch.zeros(D), torch.ones(D), target=name != 'diffusion')
                freeze_for_training(model)
                ctx, acts, tgt = batch()
                strategy_loss(name, model, ctx, acts, tgt, prob=.5, generator=torch.Generator().manual_seed(0)
                              ).mean().backward()
                for n, q in model.named_parameters():
                    self.assertEqual(q.requires_grad, n.startswith(TRAINABLE), n)
                    if not q.requires_grad:
                        self.assertIsNone(q.grad, n)
                self.assertGreater(float(model.predictor.blocks[0].attn.qkv.weight.grad.abs().sum()), 0)
                self.assertFalse(model.encoder.training or model.projector.training)


class RankingMetricTest(unittest.TestCase):
    def test_perfect_reversed_and_ties(self):
        true = torch.tensor([[1., 2., 3., 4.], [4., 1., 3., 2.]])
        perfect = ranking_metrics(true * 10, true)
        self.assertEqual((perfect['agree'], perfect['regret'], perfect['pairwise']), (1., 0., 1.))
        rev = ranking_metrics(-true, true)
        self.assertEqual((rev['agree'], rev['pairwise']), (0., 0.))
        self.assertGreater(rev['regret'], 0)
        tied = ranking_metrics(torch.tensor([[0., 1., 2.]]), torch.tensor([[1., 1., 2.]]))
        self.assertEqual(tied['pairwise'], 1.)  # the tied true pair is excluded


class CollectionPolicyContextTest(unittest.TestCase):
    """On-policy collection must feed a C-frame policy the same history as the planning agent."""

    def test_padding_and_single_frame_equivalence(self):
        from assignment.training.data.collect_onpolicy import policy_context
        z = [torch.full((D,), float(i)) for i in range(4)]
        self.assertTrue(torch.equal(policy_context(z[:1], 3), torch.stack([z[0]] * 3)))
        self.assertTrue(torch.equal(policy_context(z[:2], 3), torch.stack([z[0], z[0], z[1]])))
        self.assertTrue(torch.equal(policy_context(z[1:4], 3), torch.stack(z[1:4])))
        self.assertTrue(torch.equal(policy_context(z[3:], 1)[None], z[3][None, None]))  # released 1-frame policy


VAL_SCENES = list(range(1, 11))


def write_dataset(root, states=6, k=3, h=4, train_seeds=None):
    rng = np.random.default_rng(0)

    def shard(split, seeds, rank=0):
        n = len(seeds)
        np.savez(root / f'{split}-r{rank:03d}-00000.npz', seed=np.asarray(seeds, np.int32), step=np.zeros(n, np.int32),
                 goal=np.asarray([i % 2 for i in range(n)], np.int16),
                 past=rng.normal(size=(n, C - 1, A)).astype(np.float16),
                 chunks=rng.normal(size=(n, k, h, A)).astype(np.float16),
                 ctx=rng.normal(size=(n, C, D)).astype(np.float16),
                 tgt=rng.normal(size=(n, k, h, D)).astype(np.float16))
    shard('train', train_seeds or list(range(100, 100 + states)))
    shard('val', VAL_SCENES * 2, rank=1)
    n = len(VAL_SCENES)
    np.savez(root / 'goals.npz', seeds=np.asarray(VAL_SCENES), sub_count=np.full(n, 2),
             sub_frames=rng.integers(0, 255, size=(n, 2, *IMAGE, 3), dtype=np.uint8))
    save_model(root / 'init.pt', tiny_model(), dict(source='synthetic'))


class CpuStoreTest(unittest.TestCase):
    """--data-device cpu (pinned host shards, per-batch copy) must yield exactly the batches of the
    GPU-resident store for the same generator. Skipped without CUDA."""

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_cpu_store_matches_gpu_store(self):
        from assignment.training.training.finetune_onpolicy import Train
        from assignment.training.training.wm_strategies import sample_candidates
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(Path(tmp))
            gpu, cpu = Train(Path(tmp), 'cuda'), Train(Path(tmp), 'cuda', 'cpu')
            self.assertEqual(cpu.ctx.device.type, 'cpu')
            ga, gb = (torch.Generator('cuda').manual_seed(0) for _ in range(2))
            for x, y in zip(gpu.sample(5, ga) + sample_candidates(gpu, 3, 4, ga),
                            cpu.sample(5, gb) + sample_candidates(cpu, 3, 4, gb)):
                self.assertEqual(y.device.type, 'cuda')
                self.assertTrue(torch.equal(x, y))


class TrainCLITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_dataset(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def train(self, out, strategy, *extra):
        r = self.root
        train_wm_strategies.main(['--strategy', strategy, '--data', str(r), '--init', str(r / 'init.pt'),
                                  '--goals', str(r / 'goals.npz'), '--out', str(r / out), '--device', 'cpu',
                                  '--steps', '4', '--batch', '3', '--warmup', '2', '--horizon', '3',
                                  '--log-every', '1', '--eval-every', '2', '--save-every', '1', *extra])

    def test_resume_reproduces_an_uninterrupted_run(self):
        for strategy in ('teacher', 'self', 'scheduled', 'diffusion', 'diffusion-full'):
            with self.subTest(strategy=strategy):
                extra = (['--ss-schedule', 'cosine', '--ss-initial', '.2', '--ss-final', '.8']
                         if strategy == 'scheduled' else [])
                self.train(f'{strategy}-full', strategy, *extra)
                self.train(f'{strategy}-split', strategy, *extra, '--stop-at', '2')
                self.assertFalse((self.root / f'{strategy}-split' / 'final.pt').exists())
                self.train(f'{strategy}-split', strategy, *extra, '--resume')
                a = torch.load(self.root / f'{strategy}-full' / 'final.pt', weights_only=False)
                b = torch.load(self.root / f'{strategy}-split' / 'final.pt', weights_only=False)
                self.assertEqual(a['config'], b['config'])
                for key in a['state_dict']:
                    self.assertTrue(torch.equal(a['state_dict'][key], b['state_dict'][key]), key)
                self.assertTrue((self.root / f'{strategy}-split' / 'run-resume000002.json').exists())
                run = json.loads((self.root / f'{strategy}-full' / 'run.json').read_text())
                self.assertEqual(run['run']['strategy'], strategy)
                self.assertEqual(run['config']['noise_cond'], strategy.startswith('diffusion'))
                self.assertEqual(run['config']['noise_target'], strategy == 'diffusion-full')
                log = (self.root / f'{strategy}-full' / 'train-log.jsonl').read_text()
                rows = [json.loads(x) for x in log.splitlines()]
                evals = [x['eval'] for x in rows if 'eval' in x]
                self.assertEqual(len(evals), 3)  # steps 0, 2, 4
                self.assertEqual(len(evals[-1]['per_step']), 4)  # full recorded horizon
                probs = [x['prob'] for x in rows if 'prob' in x]
                if strategy == 'scheduled':
                    self.assertEqual(probs, [schedule_value(s, 4, 'cosine', initial=.2, final=.8) for s in range(4)])

    def test_safety_checks(self):
        self.train('run', 'teacher', '--stop-at', '1')
        with self.assertRaises(SystemExit):
            self.train('run', 'teacher')  # existing last.pt without --resume
        with self.assertRaises(SystemExit):
            self.train('run', 'teacher', '--resume', '--lr', '1e-3')  # different run settings
        with self.assertRaises(SystemExit):
            self.train('other', 'teacher', '--horizon', '9')

    def test_evaluation_cli_compares_baseline_and_variants(self):
        self.train('df', 'diffusion', '--df-pred-level', '.1')
        r = self.root
        evaluate_wm_strategies.main(['--data', str(r), '--goals', str(r / 'goals.npz'), '--device', 'cpu',
                                     '--model', f'baseline={r / "init.pt"}', '--model', f'df={r / "df" / "final.pt"}',
                                     '--pred-level', '0', '--pred-level', '.2', '--out', str(r / 'eval.json')])
        res = json.loads((r / 'eval.json').read_text())['results']
        self.assertEqual(set(res), {'baseline', 'df@0', 'df@0.2'})
        self.assertEqual(res['df@0.2']['strategy'], 'diffusion')
        for row in res.values():
            self.assertEqual(len(row['per_step']), 4)
            self.assertTrue(all(math.isfinite(row[k]) for k in ('h1', 'final', 'agree', 'pairwise', 'regret')))
        self.assertTrue((r / 'eval.md').exists())
        with self.assertRaises(SystemExit):
            evaluate_wm_strategies.main(['--data', str(r), '--goals', str(r / 'goals.npz'), '--device', 'cpu',
                                         '--model', f'baseline={r / "init.pt"}', '--out', str(r / 'eval.json')])

    def test_test_split_is_scene_disjoint_from_selection(self):
        self.train('t', 'teacher', '--test-fraction', '.4')
        run = json.loads((self.root / 't' / 'run.json').read_text())
        select, test = set(run['select_scenes']), set(run['test_scenes'])
        self.assertTrue(select and test and not select & test)
        self.assertEqual(select | test, set(VAL_SCENES))
        self.assertEqual(run['select_states'], 2 * len(select))  # training evaluated only on select scenes
        r = self.root
        evaluate_wm_strategies.main(['--data', str(r), '--goals', str(r / 'goals.npz'), '--device', 'cpu',
                                     '--model', f't={r / "t" / "final.pt"}', '--out', str(r / 'test.json')])
        out = json.loads((r / 'test.json').read_text())
        self.assertEqual((out['split'], out['test_fraction']), ('test', .4))  # fraction read from the checkpoint
        self.assertEqual(set(out['scenes']), test)
        with self.assertRaises(SystemExit):  # a different split would leak selection scenes into the test set
            evaluate_wm_strategies.main(['--data', str(r), '--goals', str(r / 'goals.npz'), '--device', 'cpu',
                                         '--model', f't={r / "t" / "final.pt"}', '--test-fraction', '.5'])

    def test_time_budget_resolves_steps_without_perturbing_the_run(self):
        self.train('timed', 'self', '--budget', 'time', '--budget-seconds', '.3', '--calibrate-steps', '2')
        run = json.loads((self.root / 'timed' / 'run.json').read_text())
        steps, cal = run['run']['steps'], run['compute']['calibration']
        self.assertEqual(steps, max(1, int(.3 // cal['sec_per_step'])))
        self.assertEqual(run['compute']['sequential_predictor_calls'], 3)  # = horizon for self-forcing
        stepped = ['--steps', str(steps)]
        r = self.root
        train_wm_strategies.main(['--strategy', 'self', '--data', str(r), '--init', str(r / 'init.pt'),
                                  '--goals', str(r / 'goals.npz'), '--out', str(r / 'stepped'), '--device', 'cpu',
                                  '--batch', '3', '--warmup', '2', '--horizon', '3', '--log-every', '1',
                                  '--eval-every', '2', '--save-every', '1', *stepped])
        a = torch.load(r / 'timed' / 'final.pt', weights_only=False)
        b = torch.load(r / 'stepped' / 'final.pt', weights_only=False)
        for key in a['state_dict']:  # calibration ran on a copy and restored the RNG
            self.assertTrue(torch.equal(a['state_dict'][key], b['state_dict'][key]), key)
        self.assertGreater(a['info']['train_s'], 0)

    def test_time_budget_resume_keeps_the_resolved_step_count(self):
        args = ('--budget', 'time', '--budget-seconds', '.3', '--calibrate-steps', '2')
        self.train('tr', 'teacher', *args, '--stop-at', '1')
        steps = torch.load(self.root / 'tr' / 'last.pt', weights_only=False)['run']['steps']
        self.train('tr', 'teacher', *args, '--resume')
        self.assertEqual(torch.load(self.root / 'tr' / 'final.pt', weights_only=False)['info']['step'], steps)

    def test_calibrate_only_writes_nothing(self):
        self.train('cal', 'teacher', '--calibrate-only', '--calibrate-steps', '1')
        self.assertFalse((self.root / 'cal').exists())

    def test_rejects_train_val_scene_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(Path(tmp), train_seeds=[100, 101, VAL_SCENES[0]])
            with self.assertRaises(SystemExit):
                train_wm_strategies.main(['--strategy', 'teacher', '--data', tmp, '--init', f'{tmp}/init.pt',
                                          '--goals', f'{tmp}/goals.npz', '--out', f'{tmp}/o', '--device', 'cpu',
                                          '--steps', '1', '--horizon', '3'])


class VisualizationTest(unittest.TestCase):
    def test_metric_helpers(self):
        from assignment.training.training.visualize_wm_strategies import bootstrap, per_state_ranking, spearman
        true = np.array([[1., 2., 3.], [3., 2., 1.]])
        pair, top1 = per_state_ranking(np.array([[1., 2., 3.], [1., 2., 3.]]), true)
        self.assertTrue(np.allclose(pair, [1., 0.]) and np.allclose(top1, [1., 0.]))
        mean, lo, hi = bootstrap(np.ones((20, 3)))
        self.assertTrue(np.allclose(mean, 1) and np.allclose(lo, 1) and np.allclose(hi, 1))
        self.assertAlmostEqual(spearman(np.arange(5.), np.arange(5.) ** 3), 1.)

    def test_figures_and_tables_are_written(self):
        from assignment.training.training import visualize_wm_strategies as viz
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            write_dataset(r)
            other = tiny_model(seed=1)
            save_model(r / 'other.pt', other, {})
            args = ['--data', str(r), '--goals', str(r / 'goals.npz'), '--device', 'cpu', '--split', 'all',
                    '--model', f'a={r / "init.pt"}', '--model', f'b={r / "other.pt"}', '--examples', '3',
                    '--out', str(r / 'fig')]
            viz.main(args)
            for stem in ('error_by_horizon', 'latent_trajectories', 'ranking_scatter', 'ranking_summary'):
                self.assertGreater((r / 'fig' / f'{stem}.png').stat().st_size, 5000, stem)
                self.assertTrue((r / 'fig' / f'{stem}.csv').exists(), stem)
            meta = json.loads((r / 'fig' / 'figures.json').read_text())
            self.assertEqual(len(meta['examples']), 3)
            self.assertEqual(len({e['scene'] for e in meta['examples']}), 3)  # distinct scenes
            self.assertEqual(meta['colors'], {'a': viz.SERIES[0], 'b': viz.SERIES[1]})
            rows = (r / 'fig' / 'error_by_horizon.csv').read_text().splitlines()
            self.assertEqual(len(rows), 1 + 2 * 4)  # header + 2 models x 4 steps
            with self.assertRaises(SystemExit):
                viz.main(args)  # never overwrites


class ScenePartitionTest(unittest.TestCase):
    def test_partition_is_deterministic_and_disjoint(self):
        seeds = list(range(100000, 100300))
        a = train_wm_strategies.scene_partition(seeds, .5)
        self.assertEqual(a, train_wm_strategies.scene_partition(list(reversed(seeds)) * 2, .5))
        self.assertFalse(set(a['select']) & set(a['test']))
        self.assertTrue(110 < len(a['test']) < 190)
        self.assertEqual(train_wm_strategies.scene_partition(seeds, 0.)['test'], [])
        smaller = set(train_wm_strategies.scene_partition(seeds, .25)['test'])
        self.assertTrue(smaller <= set(a['test']))  # nested: shrinking the test set never moves scenes into it



class ObjectiveTest(unittest.TestCase):
    def test_horizon_weights(self):
        from assignment.training.training.wm_strategies import horizon_weights
        for kind in ('uniform', 'linear', 'exp', 'final'):
            w = horizon_weights(6, kind, 1.3)
            self.assertAlmostEqual(float(w.mean()), 1., places=5)
        self.assertTrue(torch.equal(horizon_weights(4, 'uniform'), torch.ones(4)))
        self.assertTrue(close(horizon_weights(4, 'final'), torch.tensor([0., 0., 0., 4.])))
        lin = horizon_weights(4, 'linear')
        self.assertTrue(bool((lin[1:] > lin[:-1]).all()))

    def test_ranking_loss_prefers_the_true_order(self):
        from assignment.training.training.wm_strategies import ranking_loss
        true = torch.tensor([[1., 2., 3., 4.], [4., 1., 3., 2.]])
        for kind in ('listnet', 'pairwise'):
            good = ranking_loss(true * 3 + 1, true, kind)
            bad = ranking_loss(-true, true, kind)
            self.assertLess(float(good), float(bad), kind)
            self.assertAlmostEqual(float(ranking_loss(true, true * 100, kind)), float(ranking_loss(true / 100, true, kind)),
                                   places=4)  # invariant to the scale of the true costs

    def test_candidate_ranking_trains_only_the_predictor(self):
        from assignment.training.training.wm_strategies import candidate_ranking
        model = tiny_model()
        freeze_for_training(model)
        g = torch.Generator().manual_seed(3)
        s, k, h = 3, 4, 3
        ctx, past = torch.randn(s, C, D, generator=g), torch.randn(s, C - 1, A, generator=g)
        chunks, tgt = torch.randn(s, k, h, A, generator=g), torch.randn(s, k, h, D, generator=g)
        loss, per = candidate_ranking(model, ctx, past, chunks, tgt, 'listnet', 1., g)
        self.assertEqual(per.shape, (h,))
        loss.backward()
        for name, q in model.named_parameters():
            if name.startswith(('encoder.', 'projector.')):
                self.assertIsNone(q.grad, name)
        self.assertTrue(any(q.grad is not None and q.grad.abs().sum() > 0 for n, q in model.named_parameters()
                            if n.startswith('predictor.')))


class PortableCheckpointTest(unittest.TestCase):
    def test_deterministic_checkpoints_omit_diffusion_fields(self):
        from assignment.training.training.jepa import NOISE_KEYS
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.pt'
            model = tiny_model()
            save_model(path, model, {})
            ck = torch.load(path, weights_only=False)
            self.assertFalse(set(NOISE_KEYS) & set(ck['config']))  # loadable by main's JEPAConfig
            self.assertEqual(asdict(load_model(path)[0].cfg), asdict(model.cfg))
            noisy = with_noise_conditioning(model, torch.zeros(D), torch.ones(D), .1)
            save_model(path, noisy, {})
            ck = torch.load(path, weights_only=False)
            self.assertTrue(ck['config']['noise_cond'])
            self.assertAlmostEqual(load_model(path)[0].cfg.noise_pred_level, .1)


class ObjectiveCLITest(unittest.TestCase):
    setUp, tearDown, train = TrainCLITest.setUp, TrainCLITest.tearDown, TrainCLITest.train

    def test_objectives_resume_exactly(self):
        rank = ['--rank-states', '2', '--rank-candidates', '3']
        cases = {'combined': ['--objective', 'combined', '--rank-weight', '.5', *rank, '--horizon-weight', 'linear'],
                 'ranking': ['--objective', 'ranking', *rank, '--rank-loss', 'pairwise'],
                 'hexp': ['--horizon-weight', 'exp', '--horizon-gamma', '1.5']}
        for name, extra in cases.items():
            with self.subTest(objective=name):
                strategy = 'teacher' if name == 'hexp' else 'self'
                self.train(f'{name}-full', strategy, *extra)
                self.train(f'{name}-split', strategy, *extra, '--stop-at', '3')
                self.train(f'{name}-split', strategy, *extra, '--resume')
                a = torch.load(self.root / f'{name}-full' / 'final.pt', weights_only=False)
                b = torch.load(self.root / f'{name}-split' / 'final.pt', weights_only=False)
                for key in a['state_dict']:
                    self.assertTrue(torch.equal(a['state_dict'][key], b['state_dict'][key]), key)
                rows = [json.loads(x) for x in (self.root / f'{name}-full' / 'train-log.jsonl').read_text().splitlines()]
                if name != 'hexp':
                    self.assertTrue(any('rank_loss' in r for r in rows))

    def test_ranking_objective_needs_self_forcing(self):
        with self.assertRaises(SystemExit):
            self.train('bad', 'teacher', '--objective', 'ranking', '--rank-candidates', '3')



if __name__ == '__main__':
    unittest.main()
