"""Recover a Colab world-model study that was downloaded from Google Drive (a folder or ZIP file[s]).

Nothing here trains, evaluates or contacts Drive/Colab. Two actions:

  inventory SOURCE         read-only analysis of an already extracted study folder; prints what is recoverable
  import SOURCE [SOURCE..] --root NEW_ROOT
                           copy the download into a NEW study root (never merged into an existing one):

      NEW_ROOT/colab-original/   pristine, read-only copy of every file that was recovered (+ sha256 manifest)
      NEW_ROOT/equal-steps/<v>/  working copy; this is where local training resumes and writes
      NEW_ROOT/study.json        reconstructed from the launch.json files, which must all agree
      NEW_ROOT/recovery/         RECOVERY.json (what each variant is, what is missing), quarantined orphan
                                 receipts, a reconstructed export manifest, human-readable summary

SOURCE may be a study folder (the one containing equal-steps/), a folder that contains it (Google Drive adds
wrapper folders), or a .zip whose members contain an equal-steps/ component (the notebook's M1 export has a
`study/` prefix; Drive downloads have the folder name). Several SOURCEs (Drive splits big downloads into
numbered ZIP parts) are merged; a file present in two parts must be byte-identical.

Rules followed (nothing is invented):
  * Windows `:Zone.Identifier` streams and `*.tmp` files are junk and are skipped (counted in the report).
  * A recovery generation is a resume/step-N.pt plus its receipt (resume/step-N.json with the sha256). A
    receipt whose .pt is absent or whose hash differs is moved to recovery/orphans/ (kept, never deleted)
    because the trainer would otherwise refuse to start ("No valid recovery checkpoint").
  * A resume .pt without a receipt is accepted only if it loads completely, carries every state the trainer
    resumes from, and its recorded run settings equal what this branch would resolve for the variant. A
    receipt is then reconstructed from the file itself (sha256 of the bytes as received, step and metrics
    read from the state) and marked `reconstructed: true`. Integrity versus the original upload cannot be
    proven, only that the file is complete and consistent.
  * screen.pt (the 1,000-step endpoint) is taken from the download if present; otherwise it is derived from
    latest.pt only if that file's recorded step equals the screening step (the trainer's own endpoint logic).
  * A missing launch.json is rewritten from the study settings (it is a pure function of them).
  * Variants without a loadable 1,000-step model are reported as `missing`; they are never fabricated.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

JUNK_SUFFIXES = (':Zone.Identifier', '.tmp')
ANCHOR = 'equal-steps'
REQUIRED_STATE = ('step', 'best', 'run', 'config', 'train_s', 'model', 'opt', 'sched', 'data_gen', 'strat_gen',
                  'rank_gen', 'torch_rng', 'python_rng', 'numpy_rng')
SETTINGS_KEYS = ('batch', 'seed', 'lr', 'warmup', 'horizon', 'precision', 'screen_steps', 'extend_steps',
                 'test_fraction', 'eval_every', 'save_every', 'log_every', 'eval_chunk', 'data', 'init', 'goals')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def is_junk(name):
    return name.endswith(JUNK_SUFFIXES) or name == '.DS_Store'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ----------------------------------------------------------------------------------------------- sources
def find_dir_root(path):
    path = Path(path)
    if (path / ANCHOR).is_dir():
        return path
    for depth_dir in sorted(p for p in path.rglob(ANCHOR) if p.is_dir() and len(p.relative_to(path).parts) <= 4):
        return depth_dir.parent
    raise SystemExit(f'{path}: no {ANCHOR}/ folder found within 4 levels')


def zip_prefix(names):
    for n in names:
        parts = PurePosixPath(n).parts
        if ANCHOR in parts or any(p in ('bench', 'smoke') for p in parts):
            idx = parts.index(ANCHOR) if ANCHOR in parts else next(i for i, p in enumerate(parts) if p in ('bench', 'smoke'))
            return PurePosixPath(*parts[:idx])
    raise SystemExit('ZIP contains no equal-steps/ folder')


def stage_source(source, stage, seen, report):
    """Copy one source into `stage` (a directory); `seen` maps relative path -> sha256 for duplicate checks."""
    source = Path(source)
    entries = []  # (rel, opener)
    if source.is_dir():
        root = find_dir_root(source)
        for p in sorted(root.rglob('*')):
            if p.is_file():
                entries.append((p.relative_to(root).as_posix(), lambda dest, p=p: shutil.copyfile(p, dest)))
        report['sources'].append(dict(source=str(source), kind='dir', root=str(root)))
    elif zipfile.is_zipfile(source):
        archive = zipfile.ZipFile(source)
        prefix = zip_prefix(archive.namelist())
        for info in archive.infolist():
            if info.is_dir():
                continue
            member = PurePosixPath(info.filename)
            if '..' in member.parts or member.is_absolute():
                raise SystemExit(f'unsafe ZIP member: {info.filename}')
            if prefix.parts and member.parts[:len(prefix.parts)] != prefix.parts:
                continue
            rel = PurePosixPath(*member.parts[len(prefix.parts):]).as_posix()
            def opener(dest, info=info, archive=archive):
                with archive.open(info) as src, open(dest, 'wb') as out:
                    shutil.copyfileobj(src, out, 1 << 20)
            entries.append((rel, opener))
        report['sources'].append(dict(source=str(source), kind='zip', prefix=str(prefix), members=len(entries)))
    else:
        raise SystemExit(f'{source}: neither a folder nor a ZIP file')
    for rel, opener in entries:
        if is_junk(rel):
            report['junk_skipped'] += 1
            continue
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            # same relative path in another part: keep one copy, require identical bytes
            tmp = dest.with_name(dest.name + '.incoming')
            opener(tmp)
            if sha256_file(tmp) != seen[rel]:
                tmp.unlink()
                raise SystemExit(f'{rel} differs between sources; refusing to choose one')
            tmp.unlink()
            report['duplicates_identical'].append(rel)
            continue
        opener(dest)
        seen[rel] = sha256_file(dest)


# ---------------------------------------------------------------------------------------------- analysis
def torch_load(path, full=False):
    import torch
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        if not full:
            raise
        return torch.load(path, map_location='cpu', weights_only=False)


def expected_run(name, config):
    """The run settings this branch resolves for a variant (what `--resume` compares against)."""
    from assignment.training.training import train_wm_strategies as T
    from scripts.wm_experiments.colab import common
    from scripts.wm_experiments.suites import VARIANTS
    p = T.build_parser()
    args = p.parse_args([*VARIANTS[name].argv(), *common(config), '--steps', str(config['extend_steps']),
                         '--out', 'unused'])
    return T.run_config(args)


def weights_summary(path, run_expected, screen_steps):
    out = dict(file=path.name, bytes=path.stat().st_size, sha256=sha256_file(path))
    try:
        obj = torch_load(path)
        info = obj.get('info', {})
        out.update(ok=True, step=info.get('step'), tensors=len(obj['state_dict']), noise_cond=bool(obj['config'].get('noise_cond')),
                   strategy=info.get('strategy'), run_matches=info.get('run') == run_expected if info.get('run') else None,
                   trained=info.get('step') not in (0, None))
    except Exception as e:  # truncated / corrupt / wrong format
        out.update(ok=False, error=str(e)[:200])
    return out


def analyze_variant(vdir, name, config):
    """Classify one variant directory (read-only)."""
    from scripts.wm_experiments.suites import VARIANTS
    rec = dict(variant=name, strategy=VARIANTS[name].strategy if name in VARIANTS else None, known=name in VARIANTS)
    rec['files'] = sorted(p.relative_to(vdir).as_posix() for p in vdir.rglob('*') if p.is_file())
    if name not in VARIANTS:
        rec['status'] = 'unknown-variant'
        return rec
    run_expected = expected_run(name, config)
    rec['weights'] = {n: weights_summary(vdir / n, run_expected, config['screen_steps'])
                      for n in ('model.pt', 'latest.pt', 'screen.pt', 'final.pt') if (vdir / n).exists()}
    # recovery generations
    gens, orphans, reconstructed = [], [], []
    resume = vdir / 'resume'
    receipts = {p.stem: p for p in resume.glob('step-*.json')} if resume.exists() else {}
    payloads = {p.stem: p for p in resume.glob('step-*.pt')} if resume.exists() else {}
    for stem in sorted(set(receipts) | set(payloads)):
        receipt, payload = receipts.get(stem), payloads.get(stem)
        item = dict(stem=stem)
        record = None
        if receipt is not None:
            try:
                record = json.loads(receipt.read_text())
            except ValueError as e:
                item.update(problem=f'unreadable receipt: {e}')
        if receipt is not None and payload is None:
            item.update(problem='receipt without its .pt (not in the download)', step=(record or {}).get('step'),
                        metrics=(record or {}).get('metrics'))
            orphans.append(item)
            continue
        digest = sha256_file(payload)
        item.update(sha256=digest, bytes=payload.stat().st_size)
        if record is not None and record.get('sha256') != digest:
            item.update(problem=f'sha256 differs from receipt (receipt {record.get("sha256", "")[:12]}, file {digest[:12]})')
            orphans.append(item)
            continue
        try:
            state = torch_load(payload, full=True)
            missing = [k for k in REQUIRED_STATE if k not in state]
            if missing:
                raise ValueError(f'state lacks {missing}')
            if record is not None and record.get('step') != state['step']:
                raise ValueError('receipt step differs from state step')
            run_ok = state['run'] == run_expected
            item.update(step=state['step'], train_s=state.get('train_s', 0.), metrics=state.get('selection_metrics'),
                        run_matches=run_ok, best=state['best'], sched_epoch=state['sched'].get('last_epoch'),
                        optimizer_tensors=len(state['opt']['state']), has_cuda_rng='cuda_rng' in state,
                        embedded=[k for k in ('model.pt', 'latest.pt') if k in state],
                        latest_step=state['latest.pt']['info'].get('step') if 'latest.pt' in state else None)
            del state
        except Exception as e:
            item.update(problem=f'does not load as a complete state: {str(e)[:160]}')
            orphans.append(item)
            continue
        if not item['run_matches']:
            item.update(problem='recorded run settings differ from this branch\'s settings for the variant')
            orphans.append(item)
            continue
        item['receipt'] = 'original' if record is not None else 'missing'
        if record is None:
            reconstructed.append(item)
        gens.append(item)
    rec.update(generations=gens, orphan_receipts=orphans, reconstructed_receipts=[g['stem'] for g in reconstructed])
    best_state = max((g['step'] for g in gens), default=None)
    rec['latest_state_step'] = best_state
    screen = rec['weights'].get('screen.pt')
    latest = rec['weights'].get('latest.pt')
    derive = None
    if not (screen and screen.get('ok') and screen.get('step') == config['screen_steps']):
        if latest and latest.get('ok') and latest.get('step') == config['screen_steps'] and latest.get('run_matches') is not False:
            derive = 'latest.pt'
    rec['screen_source'] = 'screen.pt' if (screen and screen.get('ok') and screen.get('step') == config['screen_steps']) else derive
    if rec['screen_source'] is None:
        # a step-1000 recovery state embeds the 1,000-step weights (the trainer publishes screen.pt from it)
        for g in sorted(gens, key=lambda g: -g['step']):
            if g['step'] == config['screen_steps'] and g.get('latest_step') == config['screen_steps']:
                rec['screen_source'] = 'resume:' + g['stem']
                break
    has_screen = rec['screen_source'] is not None
    if has_screen and best_state is not None and best_state >= config['screen_steps']:
        rec['status'] = 'resumable'
        rec['note'] = f'optimizer/scheduler/RNG state at step {best_state}; extension continues exactly'
    elif has_screen and best_state is not None:
        rec['status'] = 'resumable-with-replay'
        rec['note'] = (f'1,000-step weights exist but the newest recovery state is step {best_state}; extension '
                       f'replays steps {best_state + 1}-{config["screen_steps"]} locally, then continues (mixed hardware)')
    elif has_screen:
        rec['status'] = 'weights-only'
        rec['note'] = 'valid 1,000-step weights, but no optimizer/scheduler/RNG state: cannot be extended from saved state'
    else:
        rec['status'] = 'missing'
        rec['note'] = 'no 1,000-step model in the download; the screening run must be repeated'
    return rec


def read_study_config(eq_dir):
    configs = {}
    for p in sorted(eq_dir.glob('*/launch.json')):
        configs[p.parent.name] = json.loads(p.read_text())['config']
    if not configs:
        raise SystemExit('no launch.json found: cannot reconstruct study.json without evidence')
    first = next(iter(configs.values()))
    for name, c in configs.items():
        if c != first:
            raise SystemExit(f'launch.json of {name} disagrees with the others; refusing to guess study settings')
    return first, sorted(configs)


def invocations(vdir):
    out = []
    for p in sorted(vdir.glob('invocation-*.json')):
        d = json.loads(p.read_text())
        out.append(dict(file=p.name, gpu=d['hardware']['gpu'], commit=d['commit'], torch=d['hardware']['torch'],
                        cuda=d['hardware']['cuda'], python=d['hardware']['python'], phase=d['phase'],
                        target=d['target'], resumed_from=d['resumed_from']))
    return out


def analyze_study(root):
    root = Path(root)
    eq = root / ANCHOR
    config, with_launch = read_study_config(eq)
    report = dict(study_config=config, variants={}, launch_json_present=with_launch)
    for vdir in sorted(p for p in eq.iterdir() if p.is_dir()):
        v = analyze_variant(vdir, vdir.name, config)
        v['invocations'] = invocations(vdir)
        report['variants'][vdir.name] = v
    gpus = {i['gpu'] for v in report['variants'].values() for i in v['invocations']}
    commits = {i['commit'] for v in report['variants'].values() for i in v['invocations']}
    report['colab_hardware'] = sorted(gpus)
    report['colab_commits'] = sorted(commits)
    report['other_dirs'] = {d: sorted(p.name for p in (root / d).iterdir()) for d in ('bench', 'smoke') if (root / d).exists()}
    report['study_level_files_present'] = [n for n in ('study.json', 'inputs.json', 'source.json', 'export-manifest.json')
                                           if (root / n).exists()]
    return report


def print_report(report):
    print(f'Colab hardware: {report["colab_hardware"]}   commits: {[c[:7] for c in report["colab_commits"]]}')
    print(f'Study-level files in the download: {report["study_level_files_present"] or "none (study.json/inputs.json were not downloaded)"}')
    print(f'{"variant":24} {"status":22} {"state step":10} {"screen from":12} notes')
    for name, v in report['variants'].items():
        print(f'{name:24} {v["status"]:22} {str(v.get("latest_state_step")):10} {str(v.get("screen_source")):12} '
              f'{"orphan receipts: " + str(len(v["orphan_receipts"])) if v.get("orphan_receipts") else ""}'
              f'{" reconstructed receipts: " + str(v["reconstructed_receipts"]) if v.get("reconstructed_receipts") else ""}')
        print(f'{"":24} {v.get("note", "")}')


# ------------------------------------------------------------------------------------------------ import
def make_readonly(path):
    for p in Path(path).rglob('*'):
        if p.is_file():
            p.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def build_working(report, original, root):
    """Create <root>/equal-steps/<variant> from the pristine copy, applying only evidence-backed repairs."""
    from assignment.training.training.durable_checkpoint import atomic_json
    from scripts.wm_experiments.colab import configure
    config = report['study_config']
    configure(root, config)
    pinned = Path(original) / 'inputs.json'
    if pinned.exists():
        # The Colab-time pins (HF revisions + SHA256 of every shard). `colab download` reuses an existing
        # inputs.json, so local data is checked against exactly what the Colab study used.
        shutil.copyfile(pinned, Path(root) / 'inputs.json')
    quarantine = Path(root) / 'recovery' / 'orphans'
    for name, v in report['variants'].items():
        src = Path(original) / ANCHOR / name
        dst = Path(root) / ANCHOR / name
        dst.mkdir(parents=True)
        orphan_names = {o['stem'] for o in v.get('orphan_receipts', [])}
        derived, reconstructed = [], []
        for p in sorted(src.rglob('*')):
            if not p.is_file():
                continue
            rel = p.relative_to(src)
            if rel.parts[0] == 'resume' and p.stem in orphan_names:
                q = quarantine / name / rel.name
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, q)  # orphan .pt files (hash mismatch / unloadable) are also kept, not deleted
                continue
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst / rel)
            (dst / rel).chmod(0o644)
        for g in v.get('generations', []):
            if g['receipt'] == 'missing':
                pt = dst / 'resume' / (g['stem'] + '.pt')
                atomic_json(pt.with_suffix('.json'), dict(
                    file=pt.name, sha256=g['sha256'], step=g['step'], train_s=g['train_s'], metrics=g['metrics'],
                    reconstructed=True, reconstructed_from='the .pt itself; original receipt absent from the download'))
                reconstructed.append(g['stem'])
        if v.get('screen_source') == 'latest.pt':
            shutil.copyfile(dst / 'latest.pt', dst / 'screen.pt')
            derived.append('screen.pt <- latest.pt (recorded step equals the screening step)')
        if str(v.get('screen_source')).startswith('resume:'):
            from assignment.training.training.durable_checkpoint import atomic_torch
            stem = v['screen_source'].split(':', 1)[1]
            atomic_torch(dst / 'screen.pt', torch_load(dst / 'resume' / (stem + '.pt'), full=True)['latest.pt'])
            derived.append(f'screen.pt <- latest.pt embedded in resume/{stem}.pt (step equals the screening step)')
        if not (dst / 'launch.json').exists():
            atomic_json(dst / 'launch.json', dict(variant=name, config=config, steps=config['extend_steps'], budget='steps',
                                                  benchmark_sha256=None, hardware=None))
            derived.append('launch.json rewritten from study settings')
        hardware = sorted({i['gpu'] for i in v['invocations']})
        inferred = not hardware and v['status'] != 'missing'
        if inferred:
            hardware = report['colab_hardware']   # a model exists, so it was trained somewhere: the Colab GPU
        atomic_json(dst / 'provenance.json', dict(
            variant=name, imported=now(), source='colab-import', status=v['status'], note=v.get('note'),
            hardware=hardware, hardware_inferred=inferred,
            hardware_basis=('no invocation record for this variant; inferred from the other variants of the same '
                            'study session' if inferred else 'invocation-*.json written by the Colab run'),
            colab_commits=sorted({i['commit'] for i in v['invocations']}) or report['colab_commits'],
            steps_trained_on_colab=config['screen_steps'] if v.get('screen_source') else None,
            latest_state_step=v.get('latest_state_step'), reconstructed_receipts=reconstructed, derived=derived,
            quarantined_orphans=sorted(orphan_names)))
        v['derived'], v['reconstructed_now'] = derived, reconstructed


def import_study(sources, root, backup=None):
    root = Path(root)
    if root.exists():
        raise SystemExit(f'{root} exists: import only into a NEW study root (never merged over results)')
    if backup is not None and Path(backup).exists():
        raise SystemExit(f'{backup} exists')
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.import-', dir=root.parent))
    report = dict(sources=[], junk_skipped=0, duplicates_identical=[], imported=now())
    seen = {}
    try:
        for s in sources:
            stage_source(s, stage, seen, report)
        analysis = analyze_study(stage)
        report.update(analysis)
        print_report(report)
        os.rename(stage, root)  # atomic: either the whole import exists or none of it
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    original = root / 'colab-original'
    original.mkdir()
    for child in list(root.iterdir()):
        if child.name != 'colab-original':
            shutil.move(str(child), original / child.name)
    (root / 'recovery').mkdir()
    build_working(report, original, root)
    manifest = dict(sorted(seen.items()))
    (root / 'recovery' / 'export-manifest.reconstructed.json').write_text(json.dumps(
        dict(note='Reconstructed after download: sha256 of every file as received (the original M1 export manifest '
                  'was never written). Not a proof of equality with the Drive originals.', files=manifest), indent=1))
    make_readonly(original)
    report['files_sha256'] = manifest
    (root / 'recovery' / 'RECOVERY.json').write_text(json.dumps(report, indent=1, default=str))
    if backup is not None:
        shutil.copytree(sources[0] if Path(sources[0]).is_dir() else root / 'colab-original', backup)
        make_readonly(backup)
    print(f'\nImported into {root}. Originals: {original} (read-only). Report: {root / "recovery" / "RECOVERY.json"}')
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('inventory', help='read-only analysis of an extracted study folder')
    q.add_argument('source', type=Path)
    q.add_argument('--json', type=Path, help='also write the analysis here (must not exist)')
    q = sub.add_parser('import', help='copy + repair into a NEW study root')
    q.add_argument('sources', type=Path, nargs='+')
    q.add_argument('--root', type=Path, required=True)
    q.add_argument('--backup-dir', type=Path, default=None,
                   help='also keep a verbatim, read-only copy of the first source (folder) here')
    a = p.parse_args(argv)
    if a.cmd == 'inventory':
        report = analyze_study(find_dir_root(a.source))
        print_report(report)
        if a.json:
            if a.json.exists():
                raise SystemExit(f'{a.json} exists')
            a.json.write_text(json.dumps(report, indent=1, default=str))
    else:
        import_study(a.sources, a.root, a.backup_dir)


if __name__ == '__main__':
    main()
