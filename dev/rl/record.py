"""Record side-by-side clips: frozen SmolVLA alone against SmolVLA + residual on the same layouts.

    MUJOCO_GL=egl uv run python -m dev.rl.record --seeds 1015,1004,1041 \
        --actor data/g1_rl/gripd/td3_s0/actor.pt --out data/g1_rl/gripd/clips

Per seed it writes <seed>.mp4 and <seed>.webp (animated, for pages that only take images) plus
clips.json with the outcome of both arms. Left half: base policy; right half: with the residual.
Each half shows an overview shot with the head camera (the policy's input) as an inset.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch
from dev.rl import env as E
from dev.rl.run import POLICY
from dev.rl.td3 import TD3
from PIL import Image, ImageDraw, ImageFont
from graft import sim as S
from graft.vla import VLAPolicy

W, H, INSET, BAR = 448, 400, 128, 34


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def camera(st: S.Station) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()  # world frame: robot from the front, bowl and plate in view
    cam.lookat[:] = (st.data.xpos[st.bowl_id] + st.data.xpos[st.plate_id]) / 2 + np.array(
        [0.0, 0.0, 0.1]
    )
    cam.distance, cam.azimuth, cam.elevation = 1.35, 140.0, -25.0
    return cam


def episode(env: E.ResidualEnv, seed: int, act) -> tuple[list[np.ndarray], dict]:
    (o, _), done, frames = env.reset(seed), False, []
    ren, cam = mujoco.Renderer(env.st.model, H, W), camera(env.st)

    def shot() -> None:
        ren.update_scene(env.st.data, camera=cam, scene_option=S.SHOW_VIEW)
        img = Image.fromarray(ren.render())
        head = Image.fromarray(env.st.images()["head"]).resize((INSET, INSET))
        img.paste(head, (W - INSET - 6, H - INSET - 6))
        ImageDraw.Draw(img).rectangle(
            (W - INSET - 7, H - INSET - 7, W - 6, H - 6), outline=(255, 255, 255)
        )
        frames.append(np.asarray(img))

    shot()
    while not done:
        (o, _), _, term, trunc, info = env.step(act(o))
        done = term or trunc
        shot()
    ren.close()
    return frames, info


def label(frame: np.ndarray, title: str, info: dict, final: bool) -> Image.Image:
    img = Image.new("RGB", (W, H + BAR), (18, 18, 20))
    img.paste(Image.fromarray(frame), (0, BAR))
    d = ImageDraw.Draw(img)
    d.text((8, 8), title, fill=(240, 240, 240), font=font(16))
    if final:
        ok = info["success"]
        text = (
            "success"
            if ok
            else ("failed: never grasped" if not info["grasped_once"] else "failed: not placed")
        )
        d.text(
            (W - 8, 8),
            text,
            fill=(120, 220, 140) if ok else (255, 130, 110),
            font=font(16),
            anchor="ra",
        )
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--actor", type=Path, required=True, help="trained residual actor")
    ap.add_argument("--seeds", default="1015,1004,1041", help="comma-separated layout seeds")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=2, help="keep every n-th control step (10 Hz)")
    ap.add_argument("--fps", type=int, default=10, help="playback frames per second")
    ap.add_argument("--hold", type=int, default=15, help="extra copies of the last frame")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    env = E.ResidualEnv(VLAPolicy(args.policy), E.EnvConfig())
    agent = TD3(E.OBS_DIM, E.CRITIC_EXTRA, E.ACT_DIM)
    agent.actor.load_state_dict(torch.load(args.actor, map_location="cuda"))
    arms = (
        ("SmolVLA alone", lambda o: np.zeros(E.ACT_DIM)),
        ("SmolVLA + residual", lambda o: agent.act_np(o)),
    )
    index = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        runs = [(name, *episode(env, seed, act)) for name, act in arms]
        n = max(len(f) for _, f, _ in runs)
        out = []
        for i in [*range(0, n, args.every), *([n - 1] * args.hold)]:
            row = Image.new("RGB", (2 * W + 4, H + BAR), (18, 18, 20))
            for k, (name, fr, info) in enumerate(runs):
                row.paste(
                    label(fr[min(i, len(fr) - 1)], name, info, i >= len(fr) - 1), (k * (W + 4), 0)
                )
            out.append(row)
        webp = args.out / f"{seed}.webp"
        out[0].save(
            webp,
            save_all=True,
            append_images=out[1:],
            duration=1000 // args.fps,
            loop=0,
            quality=60,
            method=4,
        )
        mp4 = args.out / f"{seed}.mp4"
        ff = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{out[0].width}x{out[0].height}",
                "-r",
                str(args.fps),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                str(mp4),
            ],
            stdin=subprocess.PIPE,
        )
        for im in out:
            ff.stdin.write(im.tobytes())
        ff.stdin.close()
        ff.wait()
        out[-1].save(args.out / f"{seed}.png")
        index.append(
            {
                "seed": seed,
                "webp": webp.name,
                "mp4": mp4.name,
                "playback_speed": args.every * args.fps / 10,
                **{
                    name: {k: info[k] for k in ("success", "grasped_once", "steps")}
                    for name, _, info in runs
                },
            }
        )
        print(json.dumps(index[-1]), flush=True)
    (args.out / "clips.json").write_text(json.dumps(index, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
