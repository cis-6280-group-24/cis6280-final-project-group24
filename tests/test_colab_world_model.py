"""Unexecuted tests for Colab data, persistence and manual orchestration."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from assignment.training.training.durable_checkpoint import (
    atomic_torch, load_generation, save_generation,
)
from assignment.training.training.finetune_onpolicy import Train, load_shards
from assignment.training.training.mapped_shards import IndexedRows, load_mapped_shards, mapped_member
from assignment.training.training.wm_strategies import sample_candidates
from scripts.wm_experiments import colab


def shards(root):
    rng = np.random.default_rng(42)
    # Unequal row counts expose accidental uniform-by-shard sampling.
    for i, n in enumerate((2, 7)):
        arrays = dict(seed=np.arange(n) + 100 * i, step=np.arange(n), goal=np.zeros(n, dtype=np.int64),
                      ctx=rng.normal(size=(n, 3, 6)).astype('float32'),
                      past=rng.normal(size=(n, 2, 4)).astype('float32'),
                      chunks=rng.normal(size=(n, 5, 4, 4)).astype('float32'),
                      tgt=rng.normal(size=(n, 5, 4, 6)).astype('float32'))
        np.savez_compressed(Path(root) / f'train-r{i:03d}.npz', **arrays)


class MappedDataTest(unittest.TestCase):
    def test_exact_arrays_and_unequal_shard_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            shards(tmp)
            eager, files = load_shards(tmp, 'train')
            mapped, mmap_files = load_mapped_shards(tmp, 'train')
            self.assertEqual(files, mmap_files)
            for key in eager:
                np.testing.assert_array_equal(eager[key], mapped[key])
                self.assertIsInstance(mapped[key], np.memmap)
            a, b = Train(tmp, 'cpu'), Train(tmp, 'cpu', 'mmap')
            ga, gb = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
            for _ in range(4):
                for x, y in zip(a.sample(64, ga), b.sample(64, gb)):
                    self.assertTrue(torch.equal(x, y))
            for x, y in zip(sample_candidates(a, 4, 3, ga), sample_candidates(b, 4, 3, gb)):
                self.assertTrue(torch.equal(x, y))
            # Existing complete caches can be reopened without changing sample order.
            again, _ = load_mapped_shards(tmp, 'train')
            np.testing.assert_array_equal(again['tgt'], eager['tgt'])

    def test_indexed_rows_preserve_multidimensional_indexing(self):
        data = np.arange(10 * 4 * 3).reshape(10, 4, 3)
        indices = np.array([1, 4, 9])
        view = IndexedRows(data, indices)
        self.assertEqual(view.shape, (3, 4, 3))
        np.testing.assert_array_equal(view[:, :, -1], data[indices][:, :, -1])
        np.testing.assert_array_equal(view[1:3], data[indices][1:3])
        np.testing.assert_array_equal(view[0], data[1])

    def test_goal_frames_are_mapped_without_changing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'goals.npz'
            frames = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
            np.savez_compressed(path, sub_frames=frames)
            view = mapped_member(path, 'sub_frames')
            self.assertIsInstance(view, np.memmap)
            np.testing.assert_array_equal(view[1], frames[1])
    def test_missing_member_fails_instead_of_changing_distribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / 'train-r000.npz', seed=np.array([0]))
            with self.assertRaises(KeyError):
                load_mapped_shards(tmp, 'train')


class RecoveryTest(unittest.TestCase):
    def test_corrupt_newest_falls_back_to_committed_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_generation(tmp, dict(step=50, value=torch.tensor([50])))
            save_generation(tmp, dict(step=100, value=torch.tensor([100])))
            receipts = list((Path(tmp) / 'resume').glob('*.json'))
            newest = next(p for p in receipts if json.loads(p.read_text())['step'] == 100)
            record = json.loads(newest.read_text())
            (newest.parent / record['file']).write_bytes(b'partial')
            state = load_generation(tmp)
            self.assertEqual(state['step'], 50)
            self.assertTrue(torch.equal(state['value'], torch.tensor([50])))

    def test_uncommitted_files_are_ignored_and_two_generations_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (50, 100, 150):
                save_generation(root, dict(step=step))
            (root / 'resume' / 'step-999999-orphan.pt').write_bytes(b'partial')
            self.assertEqual(len(list((root / 'resume').glob('*.json'))), 2)
            self.assertEqual(load_generation(root)['step'], 150)

    def test_failed_atomic_replace_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            atomic_torch(path, {'step': 1})
            with patch('assignment.training.training.durable_checkpoint.os.replace', side_effect=OSError('killed')):
                with self.assertRaises(OSError):
                    atomic_torch(path, {'step': 2})
            self.assertEqual(torch.load(path, weights_only=False)['step'], 1)

    def test_receipt_order_survives_archive_timestamp_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            import os
            save_generation(tmp, dict(step=50))
            save_generation(tmp, dict(step=100))
            for p in (Path(tmp) / 'resume').glob('*.json'):
                os.utime(p, (0, 0))
            self.assertEqual(load_generation(tmp)['step'], 100)

    def test_rng_optimizer_and_scheduler_payloads_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            parameter = torch.nn.Parameter(torch.tensor([1.0]))
            optimizer = torch.optim.AdamW([parameter], lr=1e-4)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (step + 1) / 100)
            generator = torch.Generator().manual_seed(7)
            torch.rand(10, generator=generator)
            save_generation(tmp, dict(step=50, opt=optimizer.state_dict(), sched=scheduler.state_dict(),
                                      data_gen=generator.get_state()))
            state = load_generation(tmp)
            restored = torch.Generator()
            restored.set_state(state['data_gen'])
            self.assertTrue(torch.equal(torch.rand(10, generator=generator), torch.rand(10, generator=restored)))
            optimizer.load_state_dict(state['opt'])
            scheduler.load_state_dict(state['sched'])
            self.assertEqual(scheduler.state_dict(), state['sched'])
    def test_all_corrupt_generations_fail_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_generation(tmp, dict(step=50))
            for p in (Path(tmp) / 'resume').glob('*.pt'):
                p.write_bytes(b'bad')
            with self.assertRaises(RuntimeError):
                load_generation(tmp)


class WorkflowTest(unittest.TestCase):
    def test_batch_definitions_cover_each_variant_once(self):
        names = sum(colab.BATCHES.values(), [])
        self.assertEqual(len(names), 15)
        self.assertEqual(set(names), set(colab.VARIANTS))
        self.assertEqual(len(names), len(set(names)))

    def test_configuration_cannot_change_after_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            colab.configure(tmp, dict(colab.DEFAULT))
            with self.assertRaises(ValueError):
                colab.configure(tmp, dict(colab.DEFAULT, batch=128))

    def test_completed_run_skips_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            colab.configure(root, dict(colab.DEFAULT))
            out = root / 'equal-steps' / 'self'
            out.mkdir(parents=True)
            (out / 'screen.pt').write_bytes(b'existing')
            with patch.object(colab, 'verify_inputs'), patch.object(colab, 'hardware', return_value={}),                     patch.object(colab, 'load_generation', return_value={'step': 1000}),                     patch.object(colab, 'command') as command:
                colab.run_variants(root, ['self'])
                command.assert_not_called()

    def test_completed_endpoint_is_not_overwritten_after_recovery_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            colab.configure(root, dict(colab.DEFAULT))
            out = root / 'equal-steps' / 'self'
            out.mkdir(parents=True)
            endpoint = out / 'screen.pt'
            endpoint.write_bytes(b'valid-result')
            with patch.object(colab, 'verify_inputs'), patch.object(colab, 'hardware', return_value={}), \
                    patch.object(colab, 'load_generation', return_value={'step': 950}), \
                    patch.object(colab, 'command') as command:
                with self.assertRaises(ValueError):
                    colab.run_variants(root, ['self'])
                command.assert_not_called()
            self.assertEqual(endpoint.read_bytes(), b'valid-result')
    def test_failure_stops_batch_without_launching_another_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            colab.configure(root, dict(colab.DEFAULT))
            with patch.object(colab, 'verify_inputs'), patch.object(colab, 'hardware', return_value={}),                     patch.object(colab, 'load_generation', return_value=None),                     patch.object(colab.subprocess, 'check_output', return_value='abc'),                     patch.object(colab, 'command', side_effect=RuntimeError('interrupted')) as command:
                with self.assertRaises(RuntimeError):
                    colab.run_variants(root, colab.BATCHES['1'])
                self.assertEqual(command.call_count, 1)
                args = command.call_args.args[0]
                self.assertEqual(args[args.index('--steps') + 1], '5000')
                self.assertEqual(args[args.index('--stop-at') + 1], '1000')
                self.assertIn('--durable', args)

    def test_equal_compute_rejects_cross_hardware_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            colab.configure(root, dict(colab.DEFAULT))
            bench = root / 'bench.json'
            bench.write_text(json.dumps(dict(hardware={'gpu': 'T4'}, config=colab.DEFAULT, points={})))
            with patch.object(colab, 'verify_inputs'),                     patch.object(colab, 'hardware', return_value={'gpu': 'RTX 5090'}),                     patch.object(colab, 'command') as command:
                with self.assertRaises(ValueError):
                    colab.run_variants(root, ['self'], budget='compute', bench=bench)
                command.assert_not_called()

    def test_partial_evaluations_always_get_fresh_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            colab.configure(root, dict(colab.DEFAULT))
            out = root / 'equal-steps' / 'self'
            out.mkdir(parents=True)
            (out / 'screen.pt').write_bytes(b'screen')
            def fake_command(args, log=None):
                path = Path(args[args.index('--out') + 1])
                row = dict(h1=1, h4=1, h16=1, mean=1, agree=.5, pairwise=.5, regret=1, per_step=[1]*16)
                path.write_text(json.dumps(dict(results={'released': row, 'self': row})))
            with patch.object(colab, 'verify_inputs'), patch.object(colab, 'sha256', return_value='hash'),                     patch.object(colab, 'command', side_effect=fake_command):
                first = colab.evaluate(root, figures=False)
                second = colab.evaluate(root, figures=False)
                self.assertNotEqual(first, second)
                self.assertTrue((first / 'metrics.csv').exists())
                self.assertTrue((second / 'metrics.csv').exists())

    def test_import_rejects_path_traversal_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'bad.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('../escape', 'bad')
            with self.assertRaises(ValueError):
                colab.import_archive(archive, Path(tmp) / 'new')
            with self.assertRaises(FileExistsError):
                colab.import_archive(archive, tmp)

    def test_setup_deduplicates_protected_stack_and_excludes_packaging(self):
        # Execute only the pure metadata helper, never pip or the notebook's setup body.
        import ast
        import re
        from types import SimpleNamespace
        from unittest.mock import Mock
        path = Path(__file__).parents[1] / 'assignment/training/colab_world_model.ipynb'
        notebook = json.loads(path.read_text())
        source = ''.join(next(c for c in notebook['cells'] if c['id'] == 'b3')['source'])
        helper = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.FunctionDef) and node.name == 'protected_versions')
        entries = [SimpleNamespace(metadata={'Name': name}, version=version) for name, version in (
            ('packaging', '24.0'), ('Packaging', '26.4'), ('Torch', '2.9.0'), ('torch', '2.10.0'),
            ('numpy', '2.2.0'), ('nvidia_cublas_cu12', '12.8.4'), ('nvidia-cublas-cu12', '12.8.4'),
            ('triton', '3.6.0'), ('torchvision', '0.25.0'),
        )]
        installed = {'torch': '2.10.0', 'numpy': '2.2.0', 'nvidia-cublas-cu12': '12.8.4',
                     'triton': '3.6.0', 'torchvision': '0.25.0'}
        metadata = SimpleNamespace(distributions=lambda: entries, version=Mock(side_effect=installed.__getitem__))
        namespace = {'metadata': metadata, 're': re}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), '<setup-helper>', 'exec'), namespace)
        self.assertEqual(namespace['protected_versions'](), installed)
        self.assertEqual(metadata.version.call_count, len(installed))
        self.assertNotIn('packaging', [call.args[0] for call in metadata.version.call_args_list])
    def test_notebook_is_unexecuted_and_dangerous_cells_have_fresh_gates(self):
        path = Path(__file__).parents[1] / 'assignment/training/colab_world_model.ipynb'
        notebook = json.loads(path.read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            self.assertIsNone(cell['execution_count'])
            self.assertEqual(cell['outputs'], [])
            code = ''.join(cell['source'])
            if any(call in code for call in ('study.run_variants(', 'study.evaluate(', 'study.smoke(', 'study.benchmark(')):
                self.assertIn('if authorize(', code)
        configuration = ''.join(next(c for c in notebook['cells'] if c['id'] == 'a1')['source'])
        self.assertIn('ENABLE_MANUAL_ACTIONS = False', configuration)


if __name__ == '__main__':
    unittest.main()
