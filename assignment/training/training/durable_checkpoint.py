"""Opt-in recoverable checkpoint generations for interruptible Colab sessions."""
import hashlib
import json
import os
import pickle
from pathlib import Path
import uuid

import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('wb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, obj):
    atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2).encode()))


def atomic_torch(path, obj):
    atomic_write(path, lambda f: torch.save(obj, f))


def save_generation(root, state):
    root = Path(root) / 'resume'
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'step-{state["step"]:06d}-{uuid.uuid4().hex}.pt'
    atomic_torch(path, state)
    # Receipt commits the generation; interrupted files without receipts are ignored.
    atomic_json(path.with_suffix('.json'), dict(
        file=path.name, sha256=sha256(path), step=state['step'],
        train_s=state.get('train_s', 0.), metrics=state.get('selection_metrics')))
    committed = sorted(root.glob('step-*.json'), key=lambda p: (int(p.stem.split('-')[1]), p.stat().st_mtime_ns, p.name), reverse=True)
    valid = []
    for receipt in committed:
        try:
            record = json.loads(receipt.read_text())
            payload = root / record['file']
            if payload.name == record['file'] and sha256(payload) == record['sha256']:
                valid.append((receipt, payload))
        except (OSError, ValueError, KeyError):
            pass  # Leave corrupt evidence in place; it cannot displace the previous valid generation.
    for receipt, payload in valid[2:]:
        receipt.unlink()
        payload.unlink(missing_ok=True)


def load_generation(root):
    root = Path(root) / 'resume'
    receipts = sorted(root.glob('step-*.json'), key=lambda p: (int(p.stem.split('-')[1]), p.stat().st_mtime_ns, p.name), reverse=True)
    errors = []
    for receipt in receipts:
        try:
            record = json.loads(receipt.read_text())
            path = root / record['file']
            if path.name != record['file'] or sha256(path) != record['sha256']:
                raise ValueError('checkpoint hash mismatch')
            state = torch.load(path, map_location='cpu', weights_only=False)
            if state['step'] != record['step']:
                raise ValueError('checkpoint step mismatch')
            if errors:
                print(f'Recovered step {state["step"]} after: {errors}', flush=True)
            return state
        except (OSError, ValueError, RuntimeError, EOFError, KeyError, pickle.UnpicklingError) as e:
            errors.append(f'{receipt.name}: {e}')
    if receipts:
        raise RuntimeError(f'No valid recovery checkpoint: {errors}')
    return None
