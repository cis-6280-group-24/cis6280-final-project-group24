# External artifacts

Model weights, datasets and simulator meshes are not stored in Git. The selected configuration needs three files plus the hand meshes.

| Artifact | Local path (relative to project root) | Bytes | SHA256 | Where graders can get it |
|---|---|---:|---|---|
| **S4a policy checkpoint** | `assignment/training/shared_data/step-010000.pt` | 156,962,139 | `97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338` | [GitHub Release `s4a-policy-step10000`](https://github.com/cis-6280-group-24/cis6280-final-project-group24/releases/tag/s4a-policy-step10000) (private repository; access required) |
| Released world model `smwm-c3` | `checkpoints/jepa/smwm-c3/model.pt` | 73,352,395 | `26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa` | https://huggingface.co/YongYong/cis6280-stack-world-models-v2 (`jepa/smwm-c3/model.pt`) |
| Course policy `c1` (config A) | `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` | see course README | `8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3` | same Hugging Face repo |
| Validation goals | `dataset/goals/scripted-val300-every80/goals.npz` | 102,610,256 | `806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965` | https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2 (`goals/scripted-val300-every80/goals.npz`) |
| Sharpa Wave hand XML/meshes | `assets/sharpa/wave_01/...` | 23,569 (right hand XML) | pinned upstream commit `0d19cac602f46456b819e4b6a2c09a74982c9a3e` | `bash scripts/setup.sh` / `scripts/fetch_assets.py` (public GitHub, sharpa-robotics/sharpa-urdf-usd-xml) |

| Results archive (raw evidence) | extract into repo root | 10,182,445 | `ae190f9a82c805f8f86a814f1f7f7bd9baca7a899ad5fff9670fa48a03aad2d4` | `results_archive.tar.gz` in the same release (private repository) |

## Verification performed (December 14, 2026)
- **All three selected-configuration artifacts were downloaded in full from their distribution locations and their SHA256 and byte sizes match the table:**
  the S4a release asset (156,962,139 bytes), the released world model on Hugging Face (73,352,395) and the validation goals on Hugging Face (102,610,256).
  The pinned hand XML was fetched by range request (23,569 bytes, MuJoCo XML signature) and is also obtained by `scripts/setup.sh`.
- Local copies match the same hashes ([`results/verification/local_artifacts.json`](../results/verification/local_artifacts.json)).

## S4a policy checkpoint: GitHub Release (private repository)
The checkpoint exceeds GitHub's 100 MB per-file limit, so it is distributed as a release asset, not committed to Git.
- Release: https://github.com/cis-6280-group-24/cis6280-final-project-group24/releases/tag/s4a-policy-step10000
- Asset `step-010000.pt`: 156,962,139 bytes, SHA256 `97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338` (verified by uploading from, then re-downloading to, a temporary directory).
- The release tag points at commit `6c68aeb7fff96bf256a1b692337a1a5f68f20341` (integrated submission branch, evaluated configuration). Documentation commits made later do not change the checkpoint.
- **The repository is private, so graders need repository access to download the asset** (a GitHub account with read access, authenticated with `gh` or via the release page in a browser).

Download and verify:
```bash
gh auth login                      # once; the account must have access to the private repository
gh release download s4a-policy-step10000 --repo cis-6280-group-24/cis6280-final-project-group24 \
   --pattern step-010000.pt --dir assignment/training/shared_data
echo "97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338  assignment/training/shared_data/step-010000.pt" | sha256sum --check
```
Raw result archive (optional, for inspecting per-scene results and training logs; the verified 10,182,445-byte asset was re-downloaded and its contents matched the committed file list):
```bash
gh release download s4a-policy-step10000 --repo cis-6280-group-24/cis6280-final-project-group24 --pattern results_archive.tar.gz
echo "ae190f9a82c805f8f86a814f1f7f7bd9baca7a899ad5fff9670fa48a03aad2d4  results_archive.tar.gz" | sha256sum --check
tar -xzf results_archive.tar.gz        # restores results/*/archive/ and results/preliminary/history/
```
Browser alternative: open the release link above, expand Assets, download `step-010000.pt`, then run the `sha256sum` check.
