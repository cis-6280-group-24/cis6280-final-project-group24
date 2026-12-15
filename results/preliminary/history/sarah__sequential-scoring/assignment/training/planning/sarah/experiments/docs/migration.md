# Organization and compatibility

Implementations moved into core/ and studies/. Root-level modules remain lightweight
import aliases, so existing callers and most original module commands continue to work.
The old collect/evaluate/run/report top-level commands dispatch to prediction-quality.

Use the unified command names in README.md for new work. In particular, old
trajectory_analysis.run and failure_analysis.run now require --out and accept
--results-root. Trajectory scoring is offline by default; inference requires
--recover-predictions. Paired continuation also accepts --results-root and --out.

Root SCHEMA.md, VALIDATION.md, EXTENDED.md and STATE_TIMING.md now link here.
legacy_workflows.md preserves the original pilot instructions. Historical commands
in generated reports are archival records; use current README commands to reproduce.

The saved-data importer preserves original files and hashes. Original provenance
includes paths and code locations from before the reorganization. Offline analysis
uses explicit data roots and content identities rather than requiring those original
absolute paths. Model/simulator workflows still enforce checkpoint, package and
baseline/physics-source compatibility where supported.

Validation performed during this pass:
- 27 unit tests: 26 passed; one simulator test deliberately skipped.
- Safe bundle import into a fresh temporary directory.
- Offline trajectory analysis reproduced all 120 selection/outcome rows with zero inference batches.
- Offline failure analysis reproduced event timings and candidate-5 numeric summaries.
- No scientific simulation, pretrained inference, training, commits or pushes.
