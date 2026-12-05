"""Run a hand-written recovery program on the F25 scene (bowl upside down) the way the studio does:
look, rehearse the program in a twin built from the camera estimate, and only if the rehearsal
finishes the task, run it on the simulated robot. Read-only on src/graft (imports only).

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python \
        -m dev.upside_down.run_case --program dev/upside_down/flip_roll.py --seed 1000

--mode robot_only skips the rehearsal (development only; not how the studio runs it).
Writes data/g1_upside_down/<time>_<program>_s<seed>/ (result.json, run.mp4, rehearsal.mp4).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import imageio
import mujoco
import numpy as np
from graft import bt_spec as BS
from graft import failure_cases as FC
from graft import recovery_api as RA
from graft import sim as S
from graft import twin as T

OUT = Path("data/g1_upside_down")


def overview(st: S.Station, rend: mujoco.Renderer) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = st.to_world([0.33, -0.14, -0.02])
    cam.distance, cam.azimuth, cam.elevation = 1.05, 215, -24
    rend.update_scene(st.data, camera=cam, scene_option=S.SHOW_VIEW)
    return rend.render().copy()


def bowl_state(st: S.Station) -> dict:
    R = st.data.xmat[st.bowl_id].reshape(3, 3)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
    o = st.objects()
    return {
        "bowl_xyz": [round(float(v), 4) for v in o["bowl"]],
        "plate_xyz": [round(float(v), 4) for v in o["plate"]],
        "bowl_tilt_deg": round(tilt, 1),
        "bowl_to_plate_xy_m": round(float(np.linalg.norm(o["bowl"][:2] - o["plate"][:2])), 4),
    }


def run_program(st, code, video_path=None, size=(360, 480), tint=False, max_steps=RA.MAX_STEPS):
    rend = mujoco.Renderer(st.model, *size) if video_path else None
    frames, events = [], []

    def perceive(station):
        state, _ = T.estimate(station, noise=True)
        return RA.look_result(state, station)

    trace = []
    contacts = []  # [step, ["body|body", ...]] arm contacts with the scene (debug)

    def on_step(info):
        events.extend(info.events)
        p, R = st.tcp_pose()
        Rb = st.data.xmat[st.bowl_id].reshape(3, 3)
        trace.append(np.concatenate([p, R.ravel(), st.objects()["bowl"], Rb.ravel(), [st.closure]]))
        m, d = st.model, st.data
        hits = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
            if (
                c.dist < -0.001
                and ("right" in b1 + b2)
                and not (b1.startswith("right") and b2.startswith("right"))
            ):
                hits.add(f"{b1}|{b2}")
        if hits:
            contacts.append([len(trace) - 1, sorted(hits)])

    run = RA.ProgramRun(code)
    for _ in RA.drive(run, st, perceive, on_step, max_steps=max_steps):
        if rend is not None:
            frames.append(BS.twin_frame(st, rend) if tint else overview(st, rend))
    if rend is not None:
        imageio.mimwrite(video_path, frames, fps=S.CTRL_HZ * 2, macro_block_size=8)
        rend.close()
    if video_path and trace:  # per step: tcp xyz, wrist R (9), bowl xyz, bowl R (9), closure
        np.save(str(video_path).replace(".mp4", "_trace.npy"), np.array(trace))
        Path(str(video_path).replace(".mp4", "_contacts.json")).write_text(json.dumps(contacts))
    return run, events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--program", type=Path, required=True)
    ap.add_argument("--case", default="F25")
    ap.add_argument("--seed", type=int, default=1000, help="layout seed (F25 scene overrides xy)")
    ap.add_argument("--bowl-xy", default="", help="override the case's bowl xy, e.g. 0.33,-0.22")
    ap.add_argument("--plate-xy", default="", help="override the case's plate xy")
    ap.add_argument("--yaw", type=float, default=None, help="bowl yaw, degrees")
    ap.add_argument("--mode", choices=["studio", "robot_only", "twin_only"], default="studio")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    S.GRIP = "wall_normal"
    case = next(c for c in FC.CASES if c["id"] == args.case)
    scene = dict(case["scene"])
    if args.bowl_xy:
        scene["bowl_xy"] = [float(v) for v in args.bowl_xy.split(",")]
    if args.plate_xy:
        scene["plate_xy"] = [float(v) for v in args.plate_xy.split(",")]
    if args.yaw is not None:
        scene["bowl_yaw_deg"] = args.yaw
    layout, extra = BS.scene_layout(args.seed, scene)
    code = args.program.read_text(encoding="utf-8")
    errs = RA.check_program(code)
    if errs:
        raise SystemExit("; ".join(errs))
    name = (
        f"{time.strftime('%Y%m%d-%H%M%S')}_{args.program.stem}{args.tag}_{args.case}_s{args.seed}"
    )
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "program.py").write_text(code, encoding="utf-8")
    res = {"case": args.case, "seed": args.seed, "scene": scene, "mode": args.mode}
    np.random.seed(args.seed)  # twin depth noise

    st = S.Station(layout, render=True, extra_objects=extra)
    res["start_truth"] = bowl_state(st)
    look_run, _ = run_program(st, "look()\n")  # arm out of the camera's view, as the tree's look
    state, _ = T.estimate(st, noise=True)
    res["estimate"] = RA.look_result(state, st)
    t0 = time.time()
    if args.mode in ("studio", "twin_only"):
        twin = T.build_twin(state, render=True)
        res["twin_start"] = bowl_state(twin)
        vid = None if args.no_video else out / "rehearsal.mp4"
        run, ev = run_program(twin, code, vid, tint=True)
        v = twin.success()
        v["success"] = bool(v["success"] and run.error is None)
        res["rehearsal"] = {
            **v,
            **bowl_state(twin),
            "program_error": run.error,
            "notes": run.notes,
            "steps": run.steps,
            "events": ev,
        }
        print("REHEARSAL", json.dumps(res["rehearsal"]), flush=True)
    if args.mode == "robot_only" or (args.mode == "studio" and res["rehearsal"]["success"]):
        vid = None if args.no_video else out / "run.mp4"
        run, ev = run_program(st, code, vid)
        v = st.success()
        # the tree's own check afterwards: look (arm out of view), camera estimate
        run_program(st, "look()\n")
        est, _ = T.estimate(st, noise=True)
        b, p = est.objects["bowl"], est.objects["plate"]
        cam_d = math.dist(b.xy, p.xy) if b.points >= 30 and p.points >= 30 else None
        res["robot"] = {
            **v,
            **bowl_state(st),
            "program_error": run.error,
            "notes": run.notes,
            "steps": run.steps,
            "robot_seconds": run.steps / S.CTRL_HZ,
            "events": ev,
            "camera_bowl_to_plate_m": None if cam_d is None else round(cam_d, 4),
            "camera_upright": bool(not b.tipped and not b.upside_down),
        }
        print("ROBOT", json.dumps(res["robot"]), flush=True)
    res["wall_s"] = round(time.time() - t0, 1)
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("OUT", out)


if __name__ == "__main__":
    main()
