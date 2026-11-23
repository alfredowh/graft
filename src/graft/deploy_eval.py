"""Deployment evaluation of the G1 behavior tree: main skill x recovery strategy x injected failure.

For each held-out layout seed, runs the full tree (walk in, skill, check, recoveries, escalate,
walk back) with no video and records the outcome from the log: final truth, which branch
succeeded, whether a person was asked, robot time. Parallel over seeds.

    MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.deploy_eval --main code \
        --recoveries twin_code reset_code --disturb slip --seeds 1000-1019 \
        --out data/g1_deploy/code_slip
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from tools.g1 import bt as B
from tools.g1 import sim as S


def one(job: dict) -> dict:
    try:
        return _one(job)
    except Exception as exc:  # one broken seed must not take down the cell: record it
        import traceback

        return {
            "seed": job["seed"],
            "main": job["main"],
            "recoveries": job["recoveries"],
            "disturb": job["disturb"],
            "status": "ERROR",
            "truth_success": False,
            "truth_xy_m": None,
            "passed_check": None,
            "escalated": False,
            "monitor_alarm": None,
            "robot_seconds": 0.0,
            "wall_seconds": 0.0,
            "twin_errors_m": [],
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc()[-1500:],
        }


def _one(job: dict) -> dict:
    rng = np.random.default_rng(job["seed"] + 17)
    st = S.Station(S.Layout.sample(np.random.default_rng(job["seed"])), render=job["needs_render"])
    disturb = None
    if job["disturb"] == "slip":
        disturb = {"type": "slip", "at": int(rng.integers(24, 36)), "node": f"{job['main']} policy"}
    elif job["disturb"] == "bump":
        disturb = {
            "type": "bump",
            "at": int(rng.integers(3, 10)),
            "node": f"{job['main']} policy",
            "dxy": [float(rng.uniform(0.03, 0.06)), float(rng.uniform(-0.05, 0.05))],
        }
    out = Path(job["out"]) / f"seed{job['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    ctx = B.Ctx(
        st,
        out,
        vla_path=job["vla"],
        disturb=disturb,
        render=False,
        vla_recovery_path=job.get("vla_recovery"),
    )
    if job["monitor"]:
        from tools.g1.monitor import LiveMonitor

        ctx.monitor = LiveMonitor(job["monitor"])
    root = B.build_tree(ctx, job["main"], job["recoveries"])
    res = B.run(ctx, root)
    ends = [e for e in ctx.events if e["kind"] == "end"]
    branch = next((e["node"] for e in ends if e["node"].startswith("check") and e["ok"]), None)
    row = {
        "seed": job["seed"],
        "main": job["main"],
        "recoveries": job["recoveries"],
        "disturb": job["disturb"],
        "disturb_spec": disturb,
        "status": res["status"],
        "truth_success": res["truth_final"]["success"],
        "truth_xy_m": res["truth_final"]["bowl_to_plate_xy_m"],
        "passed_check": branch,
        "escalated": any(e["kind"] == "escalate" for e in ctx.events),
        "monitor_alarm": next((e for e in ctx.events if e["kind"] == "monitor_alarm"), None),
        "robot_seconds": res["robot_seconds"],
        "wall_seconds": res["wall_seconds"],
        "twin_errors_m": [
            o["err_m"] for e in ctx.events if e["kind"] == "twin" for o in e["objects"].values()
        ],
    }
    (out / "bt_log.json").write_text(
        json.dumps({**res, "events": ctx.events, "row": row}), encoding="utf-8"
    )
    return row


def main() -> None:
    from tools.g1.collect import parse_range

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main", choices=["code", "vla"], default="code")
    ap.add_argument("--recoveries", nargs="*", default=["twin_code", "reset_code"])
    ap.add_argument("--disturb", choices=["none", "slip", "bump"], default="slip")
    ap.add_argument("--vla", default=None)
    ap.add_argument("--vla-recovery", default=None)
    ap.add_argument("--monitor", default="")
    ap.add_argument("--seeds", default="1000-1019")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("data/g1_deploy/run"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    uses_vla = args.main == "vla" or any("vla" in r for r in args.recoveries)
    jobs = [
        {
            "seed": s,
            "main": args.main,
            "recoveries": args.recoveries,
            "disturb": args.disturb,
            "vla": args.vla,
            "vla_recovery": args.vla_recovery,
            "monitor": args.monitor,
            "out": str(args.out),
            "needs_render": uses_vla,
        }
        for s in parse_range(args.seeds)
    ]
    workers = 1 if uses_vla else args.workers  # one GPU policy at a time
    rows = []
    with (
        # one process per seed: frees GPU render contexts and VLA memory between seeds
        mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool,
        (args.out / "rows.jsonl").open("w", encoding="utf-8") as f,
    ):
        for row in pool.imap_unordered(one, jobs):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                row["seed"],
                row["status"],
                "truth",
                row["truth_success"],
                "via",
                row["passed_check"],
                "escalated",
                row["escalated"],
                flush=True,
            )
    n = len(rows)
    summary = {
        "main": args.main,
        "recoveries": args.recoveries,
        "disturb": args.disturb,
        "seeds": args.seeds,
        "runs": n,
        "task_success_truth": sum(r["truth_success"] for r in rows),
        "tree_success": sum(r["status"] == "SUCCESS" for r in rows),
        "escalated": sum(r["escalated"] for r in rows),
        "check_false_positive": sum(
            r["status"] == "SUCCESS" and not r["truth_success"] for r in rows
        ),
        "by_branch": {
            b: sum(r["passed_check"] == b for r in rows)
            for b in sorted({str(r["passed_check"]) for r in rows})
        },
        "errors": sum(r["status"] == "ERROR" for r in rows),
        "mean_robot_seconds": round(float(np.mean([r["robot_seconds"] for r in rows])), 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
