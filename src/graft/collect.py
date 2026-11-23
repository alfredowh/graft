"""Collect G1 bowl-to-plate episodes from an expert (human-demo retargeting or the code policy).

Each episode: a sampled table layout (seeded), the expert's 10-D Cartesian actions at 10 Hz,
head and wrist camera frames (256 x 256), the measured 10-D state, and the success check.
Writes per episode `ep_XXXXX.npz` (low-dim) + `ep_XXXXX_head.mp4` / `_wrist.mp4`, and an
`episodes.jsonl` index. Parallel workers (one MuJoCo + EGL renderer each).

    MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.collect --expert human \
        --clips data/hurobo_e1/demos_marker_0.06 --seeds 0-11 --out data/g1_vla/raw_human
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import imageio
import numpy as np
from tools.g1 import experts as E
from tools.g1 import sim as S


def parse_range(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run_episode(job: dict) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(job["seed"])
    if job["expert"] == "code_recovery":
        layout = S.sample_recovery_layout(rng)
    else:
        layout = S.Layout.sample(rng) if job["seed"] >= 0 else S.Layout()
    st = S.Station(layout, render=not job["no_video"])
    if job["expert"] == "code_recovery":  # start from a random post-failure arm pose (not recorded)
        start = np.array(
            [rng.uniform(0.20, 0.38), rng.uniform(-0.32, -0.04), rng.uniform(0.02, 0.12)]
        )
        p0 = st.tcp_pose()[0]
        for k in range(1, 13):
            st.step(np.concatenate([p0 + (start - p0) * k / 12, S.rot6d(st.grasp_rot), [0.0]]))
    if job["expert"] == "human":
        try:
            pol = E.HumanDemoPolicy(E.load_demo(Path(job["clip"])), st)
        except E.UnusableDemo as exc:
            return {
                "episode": job["idx"],
                "expert": "human",
                "clip": Path(job["clip"]).stem,
                "seed": job["seed"],
                "skipped": str(exc),
                "success": False,
                "steps": 0,
                "bowl_to_plate_xy_m": None,
                "max_ik_err_m": None,
                "seconds": 0.0,
            }
        gen = (pol.act() for _ in iter(lambda: pol.done(), True))
        meta = pol.record
    else:
        pol = E.CodePolicy(st, start=st.tcp_pose()[0] if job["expert"] == "code_recovery" else None)
        gen = pol.actions()
        meta = {}
    states, actions, phases, frames = [], [], [], {c: [] for c in S.CAMERAS}
    events, max_err = [], 0.0
    for t, (a, phase) in enumerate(gen):
        states.append(st.state())
        if not job["no_video"]:
            for c, im in st.images().items():
                frames[c].append(im)
        info = st.step(a)
        actions.append(np.asarray(a, np.float32))
        phases.append(phase)
        max_err = max(max_err, info.wrist_err_m)
        events += [(t, e) for e in info.events]
    for _ in range(10):  # let the bowl settle before judging
        st.step(actions[-1])
    res = st.success()
    out = Path(job["out"])
    stem = f"ep_{job['idx']:05d}"
    np.savez_compressed(
        out / f"{stem}.npz",
        state=np.array(states),
        action=np.array(actions),
        phase=np.array(phases),
    )
    if not job["no_video"]:
        for c in S.CAMERAS:
            imageio.mimwrite(
                out / f"{stem}_{c}.mp4", frames[c], fps=S.CTRL_HZ, quality=8, macro_block_size=8
            )
    rec = {
        "episode": job["idx"],
        "expert": job["expert"],
        "clip": Path(job["clip"]).stem if job["clip"] else None,
        "seed": job["seed"],
        "layout": {
            "bowl_xy": layout.bowl_xy,
            "plate_xy": layout.plate_xy,
            "bowl_yaw": layout.bowl_yaw,
        },
        "steps": len(actions),
        "max_ik_err_m": round(max_err, 4),
        "events": events,
        **res,
        "mapping": meta,
        "grasp_assist": True,
        "legs": "kinematic",
        "seconds": round(time.time() - t0, 1),
    }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expert", choices=["human", "code", "code_recovery"], default="human")
    ap.add_argument("--clips", type=Path, default=Path("data/hurobo_e1/demos_marker_0.06"))
    ap.add_argument(
        "--clip-filter", default="", help="comma-separated clip stems to use (default all)"
    )
    ap.add_argument("--seeds", default="0-3", help="layout seeds, e.g. 0-11 or 0,5,9")
    ap.add_argument("--out", type=Path, default=Path("data/g1_vla/raw_human"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    clips = sorted(args.clips.glob("*.npz")) if args.expert == "human" else [None]
    if args.clip_filter:
        keep = set(args.clip_filter.split(","))
        clips = [c for c in clips if c and c.stem in keep]
    jobs = [
        {
            "expert": args.expert,
            "clip": str(c) if c else "",
            "seed": s,
            "out": str(args.out),
            "no_video": args.no_video,
        }
        for s in parse_range(args.seeds)
        for c in clips
    ]
    for i, j in enumerate(jobs):
        j["idx"] = i
    t0 = time.time()
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.out / "episodes.jsonl").open("w", encoding="utf-8") as f,
    ):
        for rec in pool.imap_unordered(run_episode, jobs):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(
                f"ep {rec['episode']:4d} {rec['clip']} seed {rec['seed']} steps {rec['steps']} "
                f"success {rec['success']} xy {rec['bowl_to_plate_xy_m']} ik {rec['max_ik_err_m']} "
                f"{rec['seconds']}s",
                flush=True,
            )
    recs = [json.loads(line) for line in (args.out / "episodes.jsonl").open(encoding="utf-8")]
    skipped = sorted({r["clip"] + ": " + r["skipped"] for r in recs if "skipped" in r})
    run = [r for r in recs if "skipped" not in r]
    ok = sum(r["success"] for r in run)
    summary = {
        "expert": args.expert,
        "episodes": len(run),
        "success": ok,
        "success_rate": round(ok / max(len(run), 1), 3),
        "skipped_clips": skipped,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
