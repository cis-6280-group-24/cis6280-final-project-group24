# External artifacts

Model weights, datasets and simulator meshes are not stored in Git. The selected configuration needs three files plus the hand meshes.

| Artifact | Local path (relative to project root) | Bytes | SHA256 | Where graders can get it |
|---|---|---:|---|---|
| **S4a policy checkpoint** | `assignment/training/shared_data/step-010000.pt` | 156,962,139 | `97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338` | **NOT YET PUBLICLY AVAILABLE** (see below) |
| Released world model `smwm-c3` | `checkpoints/jepa/smwm-c3/model.pt` | 73,352,395 | `26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa` | https://huggingface.co/YongYong/cis6280-stack-world-models-v2 (`jepa/smwm-c3/model.pt`) |
| Course policy `c1` (config A) | `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` | see course README | `8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3` | same Hugging Face repo |
| Validation goals | `dataset/goals/scripted-val300-every80/goals.npz` | 102,610,256 | `806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965` | https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2 (`goals/scripted-val300-every80/goals.npz`) |
| Sharpa Wave hand XML/meshes | `assets/sharpa/wave_01/...` | 23,569 (right hand XML) | pinned upstream commit `0d19cac602f46456b819e4b6a2c09a74982c9a3e` | `bash scripts/setup.sh` / `scripts/fetch_assets.py` (public GitHub, sharpa-robotics/sharpa-urdf-usd-xml) |

## Verification performed (December 14, 2026)
- Local S4a policy, world model and goals: SHA256 and size match the table ([`results/verification/local_artifacts.json`](../results/verification/local_artifacts.json)).
- Released world model, goals and the pinned hand XML: the **actual files** were requested with an HTTP range request and returned partial content with total
  sizes 73,352,395, 102,610,256 and 23,569 bytes, and the expected file signatures (zip/PyTorch for `.pt` and `.npz`, MuJoCo XML). Only 16 bytes of each were fetched; the full
  files were not re-downloaded here, so their hashes were checked against the Hugging Face LFS identifiers recorded in `results/verification/external_access.json` and against the local copies, not against a fresh anonymous download.
- Metadata checks alone are not treated as proof of access.

## Blocker: S4a policy checkpoint has no grader-accessible link
The file exists locally (path above, 149.7 MiB) and its hash matches the selected-configuration record, but no verified public download exists.
- It exceeds GitHub's 100 MB per-file push limit, so it cannot be committed normally; Git LFS is not installed locally and no `.gitattributes` exists.
- No GitHub release exists for the repository; the Hugging Face repositories above are not ours (write access not verified).
- **Recommended:** attach it as a GitHub Release asset (limit 2 GiB) on the submission repository. Steps for the repository owner:
  ```bash
  cd ~/projects/cis6280-final-project
  sha256sum assignment/training/shared_data/step-010000.pt   # must print 97ee842d...f4ffb338
  gh release create s4a-policy-step10000 assignment/training/shared_data/step-010000.pt \
     --repo cis-6280-group-24/cis6280-final-project-group24 \
     --title "S4a policy checkpoint (step 10000)" \
     --notes "SHA256 97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338"
  ```
  Then replace "NOT YET PUBLICLY AVAILABLE" above with the release URL and verify it with
  `curl -L -o /tmp/p.pt <url> && sha256sum /tmp/p.pt`. Alternatives: a Penn/Google Drive link shared with the course staff, or a Hugging Face model repo you own.
- Until this is done, graders can run everything except configurations that need this exact policy (all three S4a rows). Reported results do not depend on it being downloadable; they are archived in `docs/experiments/final_submission/evidence/`.

Nothing has been uploaded and no permissions were changed while preparing this document.
