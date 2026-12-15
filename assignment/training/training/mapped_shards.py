"""Disk-backed NPZ shards with unchanged global state/candidate sampling."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

KEYS = ('seed', 'step', 'goal', 'past', 'chunks', 'ctx', 'tgt')


def headers(path):
    out = {}
    with zipfile.ZipFile(path) as archive:
        for key in KEYS:
            with archive.open(key + '.npy') as stream:
                version = np.lib.format.read_magic(stream)
                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                if reader is None:
                    raise ValueError(f'unsupported NPY header {version}: {path}/{key}')
                shape, order, dtype = reader(stream)
                if dtype.hasobject or not shape:
                    raise ValueError(f'non-numeric/non-row array: {path}/{key}')
                out[key] = dict(shape=list(shape), dtype=dtype.str,
                                bytes=int(np.prod(shape)) * dtype.itemsize)
    return out


def inspect_shards(root, split):
    files = sorted(Path(root).glob(f'{split}-r*.npz'))
    if not files:
        raise ValueError(f'no {split}-r*.npz in {root}')
    descriptions = [headers(f) for f in files]
    for desc in descriptions:
        n = desc['seed']['shape'][0]
        for key in KEYS:
            if (desc[key]['shape'][0] != n or
                    desc[key]['shape'][1:] != descriptions[0][key]['shape'][1:] or
                    desc[key]['dtype'] != descriptions[0][key]['dtype']):
                raise ValueError(f'inconsistent {split} shard shape/dtype: {key}')
    return files, descriptions


def load_mapped_shards(root, split):
    files, desc = inspect_shards(root, split)
    identity = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    fingerprint = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
    parent = Path(root) / '.wm-mmap'
    parent.mkdir(exist_ok=True)
    cache = parent / f'{split}-{fingerprint}'
    if not (cache / 'complete.json').exists():
        needed = sum(d[k]['bytes'] for d in desc for k in KEYS)
        needed += max(d[k]['bytes'] for d in desc for k in KEYS) + 2**30
        if shutil.disk_usage(parent).free < needed:
            raise OSError(f'need {needed / 2**30:.1f} GiB free for {split} mmap cache')
        stage = Path(tempfile.mkdtemp(prefix='.building-', dir=parent))
        try:
            total = sum(d['seed']['shape'][0] for d in desc)
            for key in KEYS:
                shape = (total, *desc[0][key]['shape'][1:])
                dest = np.lib.format.open_memmap(stage / (key + '.npy'), mode='w+',
                                                dtype=desc[0][key]['dtype'], shape=shape)
                for path in files:
                    member = stage / 'member.npy'
                    with zipfile.ZipFile(path) as archive:
                        with archive.open(key + '.npy') as source, member.open('wb') as target:
                            shutil.copyfileobj(source, target, length=1024 * 1024)
                    source = np.load(member, mmap_mode='r', allow_pickle=False)
                    if path == files[0]:
                        offset = 0
                    rows = max(1, (16 * 2**20) // max(1, source[0].nbytes))
                    for start in range(0, len(source), rows):
                        dest[offset + start:offset + min(start + rows, len(source))] = source[start:start + rows]
                    offset += len(source)
                    del source
                    member.unlink()
                dest.flush()
                del dest
            (stage / 'complete.json').write_text(json.dumps(identity))
            os.rename(stage, cache)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    # Writable copy-on-write mappings avoid mutating cached data via torch.from_numpy.
    return {k: np.load(cache / (k + '.npy'), mmap_mode='c', allow_pickle=False) for k in KEYS}, [str(f) for f in files]


class IndexedRows:
    """A row subset materializing only the requested evaluation chunk."""
    def __init__(self, array, indices):
        self.array, self.indices = array, np.asarray(indices)
        self.shape = (len(indices), *array.shape[1:])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        first, rest = (item[0], item[1:]) if isinstance(item, tuple) else (item, ())
        return self.array[(self.indices[first], *rest)]


def mapped_member(path, key):
    """Stream one large NPZ member (e.g. goal images) to a reusable local mapping."""
    path = Path(path)
    stat = path.stat()
    fingerprint = hashlib.sha256(f'{path.name}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()[:20]
    parent = path.parent / '.wm-mmap'
    parent.mkdir(exist_ok=True)
    dest = parent / f'{fingerprint}-{key}.npy'
    if not dest.exists():
        with zipfile.ZipFile(path) as archive:
            size = archive.getinfo(key + '.npy').file_size
            if shutil.disk_usage(parent).free < size + 2**30:
                raise OSError('Insufficient disk for mapped goal frames')
            fd, tmp = tempfile.mkstemp(dir=parent, prefix='.member-')
            try:
                with os.fdopen(fd, 'wb') as target, archive.open(key + '.npy') as source:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
    return np.load(dest, mmap_mode='c', allow_pickle=False)
