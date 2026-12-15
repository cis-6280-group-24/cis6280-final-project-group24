"""Read and validate the official evaluator's JSON reports (never modifies them).

Schema (assignment/training/planning/evaluate.py, main()): one report per
(checkpoint, config, sample_seed) with keys code, kind, policy, world_model, config, split,
goals, sample_seed, seeds=[first, last], task, summary, wall_s, episodes. Each episode has
scene_seed, success, steps, max_placed, ..., agent_s, seconds. summary['mean_max_placed']
is the official "Mean boxes" (mean peak stacked boxes).
"""
import importlib.util
import json
from pathlib import Path
import sys

from . import configs as C

REPORT_KEYS = {'code', 'kind', 'policy', 'world_model', 'config', 'sample_seed', 'task', 'summary', 'episodes'}


def load_reports(directory):
    """(path, report) for every evaluator report directly inside `directory`."""
    found = []
    for path in sorted(Path(directory).glob('*.json')):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and REPORT_KEYS <= data.keys():
            found.append((path, data))
    return found


def unreadable_json(directory):
    """Top-level *.json files that do not parse (for example a report cut off by a crash)."""
    bad = []
    for path in sorted(Path(directory).glob('*.json')):
        try:
            json.loads(path.read_text())
        except (OSError, ValueError):
            bad.append(path)
    return bad


def import_records(cfg_dir):
    """{report file name: import record} for reports added with `launch.py import-report`."""
    records = {}
    for path in sorted(Path(cfg_dir).glob('imports/*/import.json')):
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        records[rec['report_file']] = rec
    return records


def timing_sources(cfg_dir):
    """{report file name: timing source} from launch and import records.

    A timing source is the hardware context agent_s was measured in: GPU uuids (or names when
    uuids are unknown), GPU count and worker count. Reports with no record map to None.
    """
    sources = {}
    for path in sorted(Path(cfg_dir).glob('launches/*/launch.json')):
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        sig = rec.get('timing_signature') or {}
        src = dict(origin='launch', gpu_uuids=tuple(sig.get('gpu_uuids') or ()), gpu_names=tuple(sig.get('gpu_names') or ()),
                   gpu_count=sig.get('gpu_count'), workers=rec.get('workers'), host=sig.get('host'),
                   record=str(path), sha256={k: a.get('sha256') for k, a in (rec.get('artifacts') or {}).items()})
        for report in (rec.get('new_reports') or {}).values():
            sources[Path(report).name] = src
    for name, rec in import_records(cfg_dir).items():
        t = rec.get('timing') or {}
        sources[name] = dict(origin='import', gpu_uuids=(), gpu_names=tuple(t.get('gpu_names') or ()),
                             gpu_count=t.get('gpu_count'), workers=t.get('workers'), host=t.get('host'),
                             record=rec.get('record_path'), sha256=dict(rec.get('asserted_sha256') or {}))
    return sources


def same_timing(a, b):
    """True only when agent_s from sources a and b may be compared: both measured by this
    workflow's launcher on the same physical GPU(s) with the same worker count."""
    return (a is not None and b is not None and a['origin'] == b['origin'] == 'launch'
            and a['gpu_uuids'] and a['gpu_uuids'] == b['gpu_uuids']
            and a['gpu_count'] == b['gpu_count'] and a['workers'] == b['workers'])


def official_scene_seeds(repo_root):
    """The evaluator's scene list: the first 300 seeds >= 100000 whose scene_split is 'val'.

    scene_split is loaded from the repository file itself (not re-implemented) and without
    importing the package __init__ files.
    """
    path = Path(repo_root) / 'assignment/training/data/signals.py'
    spec = importlib.util.spec_from_file_location('_final_eval_signals', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up in sys.modules
    spec.loader.exec_module(module)
    seeds, seed = [], C.OFFICIAL_START_SEED
    while len(seeds) < C.OFFICIAL_SCENES:
        if module.scene_split(seed) == C.OFFICIAL_SPLIT:
            seeds.append(seed)
        seed += 1
    return seeds


def _ckpt_id(path):
    """Identify a checkpoint the way the evaluator names reports: parent directory + file name."""
    if not path:
        return None
    p = Path(path)
    return f'{p.parent.name}/{p.name}'


def mismatches(report, cfg, paths, imported=False):
    """Reasons why `report` is not a run of `cfg` under the official protocol (empty = match).

    Imported reports were produced elsewhere, so their checkpoint paths differ; their checkpoint
    identity was established by SHA256 at import time instead of by path here."""
    reasons = []
    if report['kind'] != cfg.kind:
        reasons.append(f"kind {report['kind']!r} != {cfg.kind!r}")
    if report['config'] != cfg.agent:
        reasons.append(f"config {report['config']} != {cfg.agent}")
    if not imported and _ckpt_id(report['policy']) != _ckpt_id(paths[cfg.policy]):
        reasons.append(f"policy {report['policy']} is not {paths[cfg.policy]}")
    if not imported and _ckpt_id(report['world_model']) != _ckpt_id(paths['world_model']):
        reasons.append(f"world model {report['world_model']} is not {paths['world_model']}")
    want_goals = paths['goals'] if cfg.uses_goals else None
    if (bool(report.get('goals')) != bool(want_goals)
            or (not imported and _ckpt_id(report.get('goals')) != _ckpt_id(want_goals))):
        reasons.append(f"goals {report.get('goals')} is not {want_goals}")
    reasons += protocol_problems(report)
    return reasons


def protocol_problems(report, expected_seeds=None):
    """Deviations from the official protocol inside one report."""
    problems = []
    if report['task'] != C.OFFICIAL_TASK:
        problems.append(f"task {report['task']} != {C.OFFICIAL_TASK}")
    if report.get('split', C.OFFICIAL_SPLIT) != C.OFFICIAL_SPLIT:
        problems.append(f"split {report.get('split')!r}")
    if report['sample_seed'] not in C.OFFICIAL_SAMPLE_SEEDS:
        problems.append(f"sample seed {report['sample_seed']} is not one of {C.OFFICIAL_SAMPLE_SEEDS}")
    scenes = [e['scene_seed'] for e in report['episodes']]
    if len(scenes) != len(set(scenes)):
        problems.append(f'{len(scenes) - len(set(scenes))} duplicated scene seeds')
    if len(set(scenes)) != C.OFFICIAL_SCENES:
        problems.append(f'{len(set(scenes))} distinct scenes, expected {C.OFFICIAL_SCENES}')
    if expected_seeds is not None and set(scenes) != set(expected_seeds):
        missing, extra = set(expected_seeds) - set(scenes), set(scenes) - set(expected_seeds)
        problems.append(f'scene set differs from the official list ({len(missing)} missing, {len(extra)} extra)')
    if report['summary'].get('episodes') != len(scenes):
        problems.append('summary episode count does not match the episode list')
    return problems
