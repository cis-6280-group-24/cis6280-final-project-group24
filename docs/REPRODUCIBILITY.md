# Reproducibility

Do not re-run the 900-episode evaluations to inspect results: every original evaluator JSON, command, launch record and hash is archived in
[`docs/experiments/final_submission/evidence/`](experiments/final_submission/evidence/) and summarised in [`results/`](../results/README.md).

## 1. Environment
```bash
bash scripts/setup.sh                 # Python environment and Sharpa Wave meshes
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
```
Pinned versions: `requirements-lock.txt`, `requirements-worldmodel-lock.txt`. Official runs used one RTX 5090, MuJoCo 3.13.0, torch 2.14+cu130, 10 workers.

## 2. Artifacts
Download the files in [ARTIFACTS](ARTIFACTS.md) to the listed paths and check them:
```bash
sha256sum --check <<'H'
97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338  assignment/training/shared_data/step-010000.pt
26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa  checkpoints/jepa/smwm-c3/model.pt
806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965  dataset/goals/scripted-val300-every80/goals.npz
H
```
The S4a policy is a release asset in the private repository (access required):
```bash
gh auth login                      # once; the account must have access to the private repository
gh release download s4a-policy-step10000 --repo cis-6280-group-24/cis6280-final-project-group24 \
   --pattern step-010000.pt --dir assignment/training/shared_data
echo "97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338  assignment/training/shared_data/step-010000.pt" | sha256sum --check
```

Optional: the raw result archive (`results_archive.tar.gz`, same release) restores `results/*/archive/` and `results/preliminary/history/`:
```bash
gh release download s4a-policy-step10000 --repo cis-6280-group-24/cis6280-final-project-group24 --pattern results_archive.tar.gz
echo "ae190f9a82c805f8f86a814f1f7f7bd9baca7a899ad5fff9670fa48a03aad2d4  results_archive.tar.gz" | sha256sum --check
tar -xzf results_archive.tar.gz        # restores results/*/archive/ and results/preliminary/history/
```

## 3. Tests (lightweight)
```bash
python -m unittest discover -s tests -v    # 206 tests, ~1 min, needs the hand assets from step 1
```
Recorded: first run failed (3 failures, 9 errors) because `assets/sharpa/.../right_sharpa_wave.xml` was missing from the new checkout; after fixing the assets the rerun passed
(206 tests, 61.388 s, OK). Logs: [`results/verification/test_logs/`](../results/verification/test_logs/).

## 4. Reproduce the selected configuration (about 8 hours on the measured setup)
Exact block with checks: [`docs/experiments/final_submission/README.md`](experiments/final_submission/README.md#run-the-selected-configuration-ubuntu--wsl). Core command:
```bash
python -m scripts.final_evaluation.launch run --config s4a_sequential16 \
  --data-root "$PROJECT" --out-root "$OUT" --gpus 0 --workers 10 --sample-seeds 0 2 3
```
Other registered configurations: `official_planner` (A), `s4a_policy` (B), `s4a_sequential16`, `official_policy` (R), `s4a_goal16`, `s4a_elite32`, `s4a_noise_mppi`
(`python -m scripts.final_evaluation.launch list`). Compute ratios are only valid against reference planner A run on the same GPU and worker count.

## 5. Other entry points
| Task | Command / file |
|---|---|
| Aggregate official evaluations | `scripts/final_evaluation/aggregate.py` |
| Paired comparison of two reports | `python scripts/compare_evals.py NAME=a.json NAME2=b.json` |
| Small development evaluation (64 scenes) | `python -m assignment.training.planning.evaluate ... --scenes 64 --sample-seeds 0 --out-dir runs/dev_eval/<tag>` |
| Train a world-model strategy | `assignment/training/training/train_wm_strategies.py`; see [`docs/experiments/wm_training_strategies.md`](experiments/wm_training_strategies.md) |
| World-model study launcher | `scripts/wm_experiments/` (README there) |
| Policy training | `assignment/training/training/train_policy.py` |
| Released-model inference equivalence check | `python -m scripts.wm_experiments.check_inference_compatibility --data-root ... --out runs/compatibility/<new>.json` (192 checks passed) |
| Regenerate figures | `python results/analysis/make_figures.py` |

## Caveats
Closed-loop stacking is chaotic: do not expect bitwise-equal episodes on other hardware. Published course numbers and PR #7 numbers came from other machines, so compare configurations measured on the same machine (see [FAILURE_ANALYSIS](FAILURE_ANALYSIS.md)). Seeds: each episode uses `scene_seed + 1e6 * sample_seed`.
