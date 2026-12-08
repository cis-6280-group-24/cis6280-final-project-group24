# Sharing the diagnostic artifacts

## Version 1

- Filename: cis6280-diagnostics-v1.zip
- Size: 22,315,420 bytes (about 21.3 MiB)
- Files: 265 plus BUNDLE.json
- SHA256: `65e2b5a6def4bcb01afad7e2eae245742e654f3fb7711e2773909e873181f840`
- Local producer location: `experiments/bundles/cis6280-diagnostics-v1.zip`
- Companion checksum: `cis6280-diagnostics-v1.zip.sha256`

**Distribution status:** prepared and verified locally; not uploaded or published.
The PR author must attach/share this exact archive through the team's approved
shared file location and put that link in the PR. The source checkout alone does
not contain generated states. Do not pretend a download URL exists before upload.
Share the checksum through the PR/source documentation independently of the archive.

Included folders: pilot, pretrained-smoke, extended_pilot, state_timing,
trajectory_scoring, failure_timeline, paired_continuation.
Included formats: JSON, CSV, NPZ, PNG and Markdown. No checkpoints, Python code,
logs, videos, environment files or random-model fixtures are included.

Original metadata and reports are preserved byte-for-byte, including historical
absolute filesystem paths and machine/software provenance. Those paths identify
the original workspace; they are not required for offline use and should not be
treated as teammate paths. Review this provenance before sharing outside the team.
Do not edit NPZ metadata to relocate data: state hashes link predictions and outcomes.

## Import guarantees

The importer checks the externally supplied archive hash, internal per-file hashes,
file sizes, inventory consistency, allowed directory/extension names, duplicate
members, symlink entries, traversal paths and a 512 MiB expanded-size limit.
It validates the entire archive before writing the destination and refuses an
existing destination. It does not execute any archive contents or use pickle.
A checksum establishes integrity relative to the trusted expected hash, not
independent authorship or a cryptographic signature.

Read-only verification:

```bash
python -m assignment.training.planning.sarah.experiments artifacts verify \
  --archive ~/Downloads/cis6280-diagnostics-v1.zip \
  --sha256 65e2b5a6def4bcb01afad7e2eae245742e654f3fb7711e2773909e873181f840
```

See the README for import and reproduction commands.

## Create a later bundle

```bash
python -m assignment.training.planning.sarah.experiments artifacts export \
  --results-root assignment/training/planning/sarah/experiments/results \
  --archive assignment/training/planning/sarah/experiments/bundles/cis6280-diagnostics-v2.zip
```

Export only includes the named study folders, not arbitrary neighboring files.
A fresh filename is required. Record the new checksum and share a new version;
do not replace the v1 archive or rewrite old experiment provenance.
