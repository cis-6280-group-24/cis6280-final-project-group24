"""Compare released JEPA inference against the original evaluated Git revision.

Read-only model inference; no optimizer, simulator, downloads or training.
Run manually with --data-root pointing to the existing assets.
"""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import torch

from assignment.training.training import jepa as current
from assignment.training.planning.sequential import sequential_selection

ORIGINAL = "d695fcee00edc842defac725f4e0252794b6cb8c"
MODEL_SHA = "26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa"
REPO = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    checkpoint = args.data_root / "checkpoints/jepa/smwm-c3/model.pt"
    assert digest(checkpoint) == MODEL_SHA
    assert current.AMP_OVERRIDE is None
    source = subprocess.check_output(
        ["git", "show", f"{ORIGINAL}:assignment/training/training/jepa.py"], cwd=REPO)
    old = types.ModuleType("_original_evaluated_jepa")
    sys.modules[old.__name__] = old
    exec(compile(source, f"{ORIGINAL}/jepa.py", "exec"), old.__dict__)
    critical_paths = [
        "assignment/training/planning", "assignment/training/training/policy.py",
        "assignment/training/data/task.py", "cube_pick",
    ]
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", ORIGINAL, "--", *critical_paths], cwd=REPO, text=True)
    assert not changed.strip(), f"Additional inference changes: {changed}"
    shard = sorted((args.data_root / "dataset/onpolicy-smwm-c3").glob("train-*.npz"))[0]
    with np.load(shard, allow_pickle=False) as data:
        real_ctx = data["ctx"][0].astype(np.float32)
        real_actions = np.concatenate([
            np.broadcast_to(data["past"][0], (16, *data["past"][0].shape)),
            data["chunks"][0, :16],
        ], axis=1).astype(np.float32)
    goals_path = args.data_root / "dataset/goals/scripted-val300-every80/goals.npz"
    with np.load(goals_path, allow_pickle=False) as data:
        frames = data["sub_frames"][0, :3].copy()

    rows = []
    def compare(label, a, b):
        assert a.shape == b.shape and a.dtype == b.dtype, label
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        equal = torch.equal(a, b)
        error = float((a.float() - b.float()).abs().max())
        rows.append(dict(check=label, shape=list(a.shape), dtype=str(a.dtype),
                         finite=finite, bitwise_equal=equal, max_abs_error=error))
        return finite and equal

    torch.set_num_threads(2)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        original, _ = old.load_model(checkpoint, device)
        integrated, _ = current.load_model(checkpoint, device)
        assert not integrated.cfg.noise_cond and not integrated.cfg.noise_target
        assert old.amp_dtype() == current.amp_dtype()
        old_state, new_state = original.state_dict(), integrated.state_dict()
        assert old_state.keys() == new_state.keys()
        assert all(torch.equal(old_state[k], new_state[k]) for k in old_state)
        modes = [("fp32", None)]
        if device == "cuda":
            modes.append(("evaluator_autocast", current.amp_dtype()))
        for mode, dtype in modes:
            prefix = f"{device}/{mode}"
            def amp():
                return torch.autocast("cuda", dtype) if dtype else contextlib.nullcontext()
            with torch.inference_mode():
                x = torch.from_numpy(frames).to(device)[:, None]
                with amp():
                    g_old = original.encode(x)
                    g_new = integrated.encode(x)
                compare(prefix + "/real_goal_encoder", g_old, g_new)
                goals_old, goals_new = g_old[:, 0].float(), g_new[:, 0].float()
                for seed in (0, 6280):
                    gen = torch.Generator().manual_seed(seed)
                    for context in (1, 2, integrated.cfg.context):
                        horizon = 16
                        random_ctx = torch.randn(16, context, integrated.cfg.dim, generator=gen)
                        random_acts = torch.randn(
                            16, context + horizon - 1, integrated.cfg.action_dim, generator=gen)
                        cases = [("synthetic", random_ctx.to(device), random_acts.to(device))]
                        if seed == 0 and context == integrated.cfg.context:
                            cases.append(("recorded", torch.from_numpy(real_ctx).to(device)[None].expand(16, -1, -1),
                                          torch.from_numpy(real_actions).to(device)))
                        for case, ctx, acts in cases:
                            label = f"{prefix}/seed{seed}/context{context}/{case}"
                            with amp():
                                ao, an = original.action_encoder(acts), integrated.action_encoder(acts)
                                po = original.predict(ctx, ao[:, :context])
                                pn = integrated.predict(ctx, an[:, :context])
                                ro = original.rollout(ctx, ao, horizon)
                                rn = integrated.rollout(ctx, an, horizon)
                            compare(label + "/action_encoder", ao, an)
                            compare(label + "/predict", po, pn)
                            compare(label + "/rollout16", ro, rn)
                            for index in (0, len(goals_old) - 1):
                                gap = torch.ones(len(goals_old), device=device)
                                so = sequential_selection(ro, goals_old, gap, index, .25)
                                sn = sequential_selection(rn, goals_new, gap, index, .25)
                                rows.append(dict(check=label + f"/selection{index}", winner_original=so[0],
                                                 winner_integrated=sn[0], bitwise_equal=so[0] == sn[0]))
                                compare(label + f"/arrivals{index}", so[1], sn[1])
                                compare(label + f"/progress{index}", so[2], sn[2])
            print(f"Completed {prefix}", flush=True)
        del original, integrated
    passed = all(r["bitwise_equal"] and r.get("finite", True) for r in rows)
    result = dict(passed=passed, checks=len(rows), original_commit=ORIGINAL,
                  integrated_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                  original_source_sha256=hashlib.sha256(source).hexdigest(),
                  integrated_source_sha256=digest(current.__file__), checkpoint_sha256=MODEL_SHA,
                  shard=str(shard), shard_sha256=digest(shard), goals_sha256=digest(goals_path),
                  script_sha256=digest(__file__),
                  torch_version=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                  cudnn_tf32=torch.backends.cudnn.allow_tf32, results=rows,
                  limitations="Finite input comparison, not a closed-loop evaluation or proof for every possible input. "
                  "Same hardware/software; synthetic planner gaps used for scoring comparison.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("passed", "checks", "gpu")}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
