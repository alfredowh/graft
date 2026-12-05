"""Headless check of Unitree's pretrained G1 walking policy in MuJoCo.

Runs `deploy/pre_train/g1/motion.pt` from unitree_rl_gym on the 12-DoF G1 (legs only) exactly as
its `deploy/deploy_mujoco/deploy_mujoco.py` does (PD at 500 Hz, policy at 50 Hz, same observation),
but without the interactive viewer. Follows a schedule of velocity commands, measures how well the
base tracks each one, detects falls (pelvis below 0.5 m), and writes walk.mp4, steps.jsonl and
summary.json. Nothing is trained. Runs in its own venv:

    MUJOCO_GL=egl uv run python scripts/g1_walk_mujoco.py --out data/g1_walk/check01

Run it from the ANTS repo root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch
import yaml

from graft.paths import UNITREE_RL_GYM as ROOT

# (duration s, [vx m/s, vy m/s, yaw rate rad/s]): stand, walk, faster, turn, sideways, back, stop
SCHEDULE = [
    (2.0, [0.0, 0.0, 0.0]),
    (5.0, [0.5, 0.0, 0.0]),
    (4.0, [0.8, 0.0, 0.0]),
    (4.0, [0.5, 0.0, 0.5]),
    (3.0, [0.0, 0.3, 0.0]),
    (3.0, [-0.3, 0.0, 0.0]),
    (3.0, [0.0, 0.0, 0.0]),
]


def gravity_orientation(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = q
    return np.array(
        [2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)]
    )


def yaw_of(q: np.ndarray) -> float:
    qw, qx, qy, qz = q
    return float(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/g1_walk/check01"))
    ap.add_argument("--seed", type=int, default=0, help="initial joint noise seed (0 = none)")
    ap.add_argument("--push", type=float, default=0.0, help="lateral push in N at t=8 s for 0.2 s")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "deploy/deploy_mujoco/configs/g1.yaml").read_text("utf-8"))
    kps, kds = np.array(cfg["kps"]), np.array(cfg["kds"])
    default = np.array(cfg["default_angles"], dtype=np.float32)
    dt, dec, n_act = cfg["simulation_dt"], cfg["control_decimation"], cfg["num_actions"]
    cmd_scale = np.array(cfg["cmd_scale"], dtype=np.float32)

    m = mujoco.MjModel.from_xml_path(str(ROOT / "resources/robots/g1_description/scene.xml"))
    d = mujoco.MjData(m)
    m.opt.timestep = dt
    if args.seed:
        rng = np.random.default_rng(args.seed)
        d.qpos[7:] += rng.normal(0, 0.03, n_act)
    policy = torch.jit.load(str(ROOT / "deploy/pre_train/g1/motion.pt"))
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    action = np.zeros(n_act, dtype=np.float32)
    target = default.copy()
    obs = np.zeros(cfg["num_obs"], dtype=np.float32)
    renderer = None if args.no_video else mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.0, 135, -15
    frames, log = [], (args.out / "steps.jsonl").open("w", encoding="utf-8")
    segments, fell_at, counter = [], None, 0

    for seg_i, (dur, cmd) in enumerate(SCHEDULE):
        cmd = np.array(cmd, dtype=np.float32)
        vel = []
        for _ in range(int(dur / dt)):
            t = counter * dt
            d.qfrc_applied[:] = 0
            if args.push and 8.0 <= t < 8.2:
                d.xfrc_applied[pelvis, 1] = args.push
            else:
                d.xfrc_applied[pelvis, :] = 0
            d.ctrl[:] = (target - d.qpos[7:]) * kps - d.qvel[6:] * kds
            mujoco.mj_step(m, d)
            counter += 1
            if counter % dec:
                continue
            quat = d.qpos[3:7]
            phase = (counter * dt) % 0.8 / 0.8
            obs[:3] = d.qvel[3:6] * cfg["ang_vel_scale"]
            obs[3:6] = gravity_orientation(quat)
            obs[6:9] = cmd * cmd_scale
            obs[9 : 9 + n_act] = (d.qpos[7:] - default) * cfg["dof_pos_scale"]
            obs[9 + n_act : 9 + 2 * n_act] = d.qvel[6:] * cfg["dof_vel_scale"]
            obs[9 + 2 * n_act : 9 + 3 * n_act] = action
            obs[9 + 3 * n_act :] = [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
            with torch.no_grad():
                action = policy(torch.from_numpy(obs).unsqueeze(0)).numpy().squeeze()
            target = action * cfg["action_scale"] + default
            # base velocity in the heading frame (what the command means)
            yaw = yaw_of(quat)
            c, s = np.cos(yaw), np.sin(yaw)
            v = d.qvel[:3]
            v_body = [c * v[0] + s * v[1], -s * v[0] + c * v[1], d.qvel[5]]
            z = float(d.xpos[pelvis][2])
            if fell_at is None and z < 0.5:
                fell_at = round(counter * dt, 2)
            vel.append(v_body)
            log.write(
                json.dumps(
                    {
                        "t": round(counter * dt, 3),
                        "cmd": cmd.tolist(),
                        "base_xy": np.round(d.qpos[:2], 3).tolist(),
                        "pelvis_z": round(z, 3),
                        "yaw": round(yaw, 3),
                        "v_heading": np.round(v_body, 3).tolist(),
                    }
                )
                + "\n"
            )
            if renderer is not None and counter % (dec * 2) == 0:  # 25 fps
                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.7]
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
        vel = np.array(vel)
        half = vel[len(vel) // 2 :]  # skip the transition into the new command
        segments.append(
            {
                "segment": seg_i,
                "cmd": cmd.tolist(),
                "mean_v_second_half": np.round(half.mean(0), 3).tolist(),
                "abs_err": np.round(np.abs(half.mean(0) - cmd), 3).tolist(),
            }
        )
    log.close()
    summary = {
        "policy": str(ROOT / "deploy/pre_train/g1/motion.pt"),
        "model": "g1_12dof (scene.xml)",
        "seed": args.seed,
        "push_N": args.push,
        "duration_s": round(counter * dt, 2),
        "fell_at_s": fell_at,
        "distance_m": round(float(np.linalg.norm(d.qpos[:2])), 3),
        "final_pelvis_z": round(float(d.xpos[pelvis][2]), 3),
        "segments": segments,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "segments"}))
    for sgm in segments:
        print(sgm)
    if frames:
        imageio.mimwrite(args.out / "walk.mp4", frames, fps=25, macro_block_size=8)


if __name__ == "__main__":
    main()
