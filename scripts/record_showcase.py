#!/usr/bin/env python3
"""Record presentation videos of policy episodes at high resolution.

Replays one evaluation episode exactly as evaluate.py does (same checkpoint, scene seed, sample
seed and 128 px agent input), and renders every control step (10 Hz) from both cameras with a
separate 480x480 renderer, tiled to 960x480, with a text overlay. The policy's input is unchanged,
so its behaviour is the same as in evaluation. The script prints the replayed outcome so it can be
checked against the evaluation report (GPU sampling can make a replay differ).

    MUJOCO_GL=egl python scripts/record_showcase.py runs/policy/stage4/s4a/step-010000.pt \
        --world-model checkpoints/jepa/smwm-c3/model.pt --config '{"generate":16,"execute":1,"noise_scale":0.5}' \
        --seed 103099 --label "New policy (s4a)" --out runs/showcase/s4a_103099.mp4
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('MUJOCO_GL', 'egl')


def overlay(frame, lines):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, 'RGBA')
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 20)
    except OSError:
        font = ImageFont.load_default()
    pad, h = 8, 26
    width = max(draw.textlength(t, font=font) for t in lines) + 2*pad
    draw.rectangle([0, 0, width, h*len(lines)+pad], fill=(0, 0, 0, 150))
    for i, t in enumerate(lines):
        draw.text((pad, pad//2 + i*h), t, fill=(255, 255, 255, 255), font=font)
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--world-model', type=Path, required=True)
    p.add_argument('--config', default='{}', help='JSON agent kwargs, as in evaluate.py --configs')
    p.add_argument('--seed', type=int, required=True, help='Scene seed')
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--label', default='Policy')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--size', type=int, default=480, help='Pixels per camera (offscreen limit 640x480)')
    p.add_argument('--fps', type=int, default=30, help='Playback fps; control runs at 10 Hz, so 30 = 3x speed')
    p.add_argument('--hold', type=float, default=2., help='Seconds to hold the last frame')
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--target-count', type=int, default=4)
    args = p.parse_args()

    import imageio
    import mujoco
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.agent import LatentPolicyAgent
    from cube_pick.env import CAMERAS, DT

    agent = LatentPolicyAgent(str(args.checkpoint), 'cuda', world_model=str(args.world_model), **json.loads(args.config))
    agent.reset(args.seed + 1_000_000*args.sample_seed)
    task = TaskConfig(target_count=args.target_count, horizon=args.horizon, terminate_on_ground=False)
    env = StackTaskEnv(task, args.seed)
    env.reset(('init', args.seed))
    env.env.resolution = 128
    sim = env.env
    hires = mujoco.Renderer(sim.model, height=args.size, width=args.size)

    def shot():
        views = []
        for camera in CAMERAS:
            hires.update_scene(sim.data, camera=camera)
            views.append(hires.render().copy())
        return np.concatenate(views, axis=1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + '.tmp.mp4')
    writer = imageio.get_writer(tmp, fps=args.fps, codec='libx264', quality=None,
                                ffmpeg_params=['-crf', '20', '-preset', 'slow', '-pix_fmt', 'yuv420p',
                                               '-movflags', '+faststart'])
    placed, max_placed, info, block = 0, 0, {}, None
    speed = args.fps*DT

    def text(step, done=None):
        lines = [f'{args.label}   scene {args.seed}',
                 f't = {step*DT:5.1f} s   boxes stacked: {placed}   ({speed:g}x speed)']
        if done:
            lines.append(done)
        return lines

    try:
        writer.append_data(overlay(shot(), text(0)))
        for step in range(task.horizon):
            if step % STRIDE == 0:
                block = agent.step(np.concatenate(list(sim.render()), axis=1))
            _, _, terminated, truncated, info = env.step(block[step % STRIDE])
            placed = int(info['placed'])
            max_placed = max(max_placed, placed)
            last = terminated or truncated
            done = None
            if last:
                done = 'SUCCESS: 4 boxes stacked' if info.get('success') else f'END: peak {max_placed}, final {info.get("count", placed)}'
            writer.append_data(overlay(shot(), text(step+1, done)))
            if last:
                break
        final = overlay(shot(), text(step+1, done or f'END: peak {max_placed}, final {info.get("count", placed)}'))
        for _ in range(int(args.hold*args.fps)):
            writer.append_data(final)
    finally:
        writer.close()
        env.close()
    tmp.replace(args.out)
    print(json.dumps(dict(seed=args.seed, sample_seed=args.sample_seed, steps=step+1, success=bool(info.get('success')),
                          max_placed=max_placed, final_count=int(info.get('count', placed)), out=str(args.out),
                          mb=round(args.out.stat().st_size/2**20, 2))))


if __name__ == '__main__':
    main()
