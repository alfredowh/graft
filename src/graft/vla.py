"""SmolVLA policy wrapper for the G1 station and a held-out evaluation CLI.

`VLAPolicy` loads a fine-tuned SmolVLA checkpoint (LeRobot), maps the station's head and wrist
images and 10-D TCP state to the policy's inputs, and returns 10-D TCP actions (its internal
action chunk queue is used as is). The behavior tree's VLA skill uses the same class.

    MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.vla \
        --policy data/g1_vla/train/smolvla_human/checkpoints/last/pretrained_model \
        --seeds 1000-1029 --out data/g1_vla/eval/smolvla_human
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch
from tools.g1 import sim as S

TASK = "put the bowl on the plate"


class VLAPolicy:
    name = "smolvla"

    def __init__(
        self,
        path: str | Path,
        device: str = "cuda",
        task: str = TASK,
        n_action_steps: int | None = None,
    ):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.path = str(path)
        self.policy = SmolVLAPolicy.from_pretrained(self.path).to(device).eval()
        if n_action_steps:  # actions executed per predicted chunk (re-plan more often than 50)
            self.policy.config.n_action_steps = n_action_steps
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=self.path
        )
        self.device, self.task = device, task
        cams = sorted(
            k for k, f in self.policy.config.input_features.items() if f.type.name == "VISUAL"
        )
        # training used --rename_map head -> camera1, wrist -> camera2 (camera3 is an empty slot)
        self.cam_keys = {"head": cams[0], "wrist": cams[1]}

    def reset(self) -> None:
        self.policy.reset()

    def act(self, station: S.Station) -> np.ndarray:
        obs = {
            k: torch.from_numpy(station.images()[cam])
            .permute(2, 0, 1)
            .float()
            .div(255)
            .unsqueeze(0)
            for cam, k in self.cam_keys.items()
        }
        obs["observation.state"] = torch.from_numpy(station.state()).unsqueeze(0)
        obs["task"] = [self.task]
        obs = self.pre(obs)
        with torch.inference_mode():
            a = self.policy.select_action(obs)
        return self.post(a).cpu().numpy().reshape(-1)[:10]


def run_vla(
    station: S.Station,
    vla: VLAPolicy,
    max_steps: int = 260,
    frames: list | None = None,
    cam: mujoco.MjvCamera | None = None,
    renderer: mujoco.Renderer | None = None,
) -> dict:
    """Roll the VLA out until the bowl stays on the plate (released) for 10 steps or max_steps."""
    vla.reset()
    ok_streak, events = 0, []
    for t in range(max_steps):
        info = station.step(vla.act(station))
        events += [(t, e) for e in info.events]
        if frames is not None and renderer is not None:
            renderer.update_scene(station.data, camera=cam, scene_option=S.SHOW_VIEW)
            frames.append(renderer.render().copy())
        ok_streak = ok_streak + 1 if station.success()["success"] else 0
        if ok_streak >= 10:
            break
    return {"steps": t + 1, "events": events, **station.success()}


def overview_camera(station: S.Station) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = station.to_world([0.34, -0.12, -0.02])
    cam.distance, cam.azimuth, cam.elevation = 1.0, 200, -28
    return cam


def main() -> None:
    from tools.g1.collect import parse_range

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument(
        "--seeds", default="1000-1029", help="held-out layout seeds (training used 0-19)"
    )
    ap.add_argument("--out", type=Path, default=Path("data/g1_vla/eval/smolvla_human"))
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--n-action-steps", type=int, default=None, help="actions run per chunk")
    ap.add_argument(
        "--videos", type=int, default=6, help="save an overview video for the first N episodes"
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    vla = VLAPolicy(args.policy, n_action_steps=args.n_action_steps)
    recs = []
    with (args.out / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for i, seed in enumerate(parse_range(args.seeds)):
            t0 = time.time()
            st = S.Station(S.Layout.sample(np.random.default_rng(seed)))
            frames = [] if i < args.videos else None
            r = mujoco.Renderer(st.model, 480, 640) if frames is not None else None
            res = run_vla(st, vla, args.max_steps, frames, overview_camera(st), r)
            res.update({"seed": seed, "seconds": round(time.time() - t0, 1)})
            if frames:
                imageio.mimwrite(
                    args.out / f"seed{seed}.mp4", frames, fps=S.CTRL_HZ * 2, macro_block_size=8
                )
            f.write(json.dumps(res) + "\n")
            f.flush()
            recs.append(res)
            print(
                f"seed {seed} success {res['success']} xy {res['bowl_to_plate_xy_m']} "
                f"steps {res['steps']} "
                f"events {[e for _, e in res['events']]}",
                flush=True,
            )
    ok = sum(r["success"] for r in recs)
    summary = {
        "policy": str(args.policy),
        "seeds": args.seeds,
        "episodes": len(recs),
        "success": ok,
        "success_rate": round(ok / max(len(recs), 1), 3),
        "grasped": sum(any(e == "grasp" for _, e in r["events"]) for r in recs),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
