"""Collect code-program demonstrations with a chosen bowl grip (default grip D, "wall_normal").

`graft.collect` starts its workers with spawn, so a grip set in the parent never reaches them.
This runs the same `run_episode` with a worker initializer that sets `sim.GRIP`; the output has
the same format, so `graft.to_lerobot` reads it unchanged.

    MUJOCO_GL=egl uv run python -m dev.rl.collect_grip --seeds 0-299 \
        --out data/g1_rl/gripd/demos
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

from graft import sim as S
from graft.collect import parse_range, run_episode


def set_grip(grip: str) -> None:
    S.GRIP = grip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grip", default="wall_normal", choices=sorted(S.GRIPS))
    ap.add_argument("--seeds", default="0-299", help="layout seeds, e.g. 0-299 or 0,5,9")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no-video", action="store_true", help="success check only, no frames")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        {"expert": "code", "clip": "", "seed": s, "out": str(args.out), "no_video": args.no_video}
        | {"idx": i}
        for i, s in enumerate(parse_range(args.seeds))
    ]
    t0, recs = time.time(), []
    with (
        mp.get_context("spawn").Pool(args.workers, set_grip, (args.grip,)) as pool,
        (args.out / "episodes.jsonl").open("w", encoding="utf-8") as f,
    ):
        for rec in pool.imap_unordered(run_episode, jobs):
            rec["grip"] = args.grip
            recs.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    summary = {
        "expert": "code",
        "grip": args.grip,
        "episodes": len(recs),
        "success": sum(r["success"] for r in recs),
        "mean_steps": round(sum(r["steps"] for r in recs) / len(recs), 1),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
