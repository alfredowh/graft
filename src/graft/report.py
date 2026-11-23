"""Collect the G1 showcase results (logged runs only) into one JSON + assets for the report page.

    sims/.venv-lerobot/bin/python -m tools.g1.report --out data/g1_report

Reads: data/g1_vla (collection, datasets, training logs, evals), data/g1_monitor (fit, score),
data/g1_deploy (deployment matrix), data/g1_bt/<showcase> (tree, timeline, twin snapshots, video).
Writes data/g1_report/report_data.json and data/g1_report/assets/*.png|mp4.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import imageio.v3 as iio
import numpy as np

D = Path("data")


def jload(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def train_curve(log: Path) -> list[dict]:
    if not log.exists():
        return []
    txt = log.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n")
    out = []
    for m in re.finditer(
        r"step:(\d+)\S*\s.*?loss:([\d.]+).*?lr:([\deE.+-]+).*?updt_s:([\d.]+)", txt
    ):
        out.append(
            {"step": int(m[1]), "loss": float(m[2]), "lr": float(m[3]), "updt_s": float(m[4])}
        )
    return out


def contact_sheet(video: Path, n: int, width: int = 320, rows: int = 1) -> np.ndarray | None:
    if not video.exists():
        return None
    frames = iio.imread(video)
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    tiles = []
    for i in idx:
        f = frames[i]
        step = max(1, f.shape[1] // width)
        tiles.append(f[::step, ::step])
    per = -(-len(tiles) // rows)
    return np.concatenate(
        [np.concatenate(tiles[i * per : (i + 1) * per], 1) for i in range(rows)], 0
    )


def clip_table() -> list[dict]:
    summ = jload(D / "g1_vla/train_human/summary.json", {})
    skipped = {s.split(":")[0]: s.split(": ", 1)[1] for s in summ.get("skipped_clips", [])}
    recs = [r for r in jsonl(D / "g1_vla/train_human/episodes.jsonl") if "skipped" not in r]
    rows = []
    for clip in sorted({r["clip"] for r in recs} | set(skipped)):
        if clip in skipped:
            rows.append({"clip": clip, "usable": False, "reason": skipped[clip]})
            continue
        rs = [r for r in recs if r["clip"] == clip]
        rows.append(
            {
                "clip": clip,
                "usable": True,
                "episodes": len(rs),
                "success": sum(r["success"] for r in rs),
                "mean_xy_cm": round(100 * float(np.mean([r["bowl_to_plate_xy_m"] for r in rs])), 2),
                "demo_bowl_to_plate_m": round(rs[0]["mapping"].get("demo_bowl_to_plate_m", 0), 3),
            }
        )
    return rows


def bump_map() -> dict:
    """Where each scored bump left the bowl, against the layout box the skills were trained on."""
    from tools.g1 import sim as S
    from tools.g1.monitor import score_jobs

    out = {"box": {"x": [0.30, 0.38], "y": [-0.27, -0.16]}, "runs": {}}
    for name in ("vla_score", "vla_v2_score", "code_score"):
        rows = jsonl(D / "g1_monitor" / name / "score.jsonl")
        if not rows or name == "vla_v2_score" and "vla" in out["runs"]:
            continue  # v2 re-runs the same seeds and bumps; one copy is enough
        res = {(r["seed"], r["kind"]): r["success"] for r in rows}
        pts = []
        for seed, kind, _, _, dxy in score_jobs(sorted({r["seed"] for r in rows})):
            if kind != "bump" or (seed, kind) not in res:
                continue
            lay = S.Layout.sample(np.random.default_rng(seed))
            x, y = float(lay.bowl_xy[0] + dxy[0]), float(lay.bowl_xy[1] + dxy[1])
            pts.append(
                {
                    "seed": seed,
                    "x0": float(lay.bowl_xy[0]),
                    "y0": float(lay.bowl_xy[1]),
                    "x": x,
                    "y": y,
                    "success": res[(seed, kind)],
                }
            )
        out["runs"][name.replace("_score", "")] = pts
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=D / "g1_report")
    ap.add_argument("--showcase", type=Path, default=D / "g1_bt/showcase")
    args = ap.parse_args()
    assets = args.out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    rep: dict = {"generated_from": "logged runs under data/ (no hand-entered numbers)"}
    rep["reach_map"] = jload(args.out / "reach_map.json")
    rep["twin_bias"] = jload(args.out / "twin_bias.json")
    rep["clips"] = clip_table()
    rep["experts"] = {
        "code_test": jload(D / "g1_vla/test_code/summary.json"),
        "human_train": {
            k: v
            for k, v in (jload(D / "g1_vla/train_human/summary.json") or {}).items()
            if k != "skipped_clips"
        },
        "recovery_train": jload(D / "g1_vla/train_recovery/summary.json"),
    }
    info = jload(D / "g1_vla/lerobot_human/meta/info.json", {})
    rep["dataset"] = {
        "episodes": info.get("total_episodes"),
        "frames": info.get("total_frames"),
        "fps": info.get("fps"),
        "features": {k: v.get("shape") for k, v in info.get("features", {}).items()},
    }
    rep["training"] = {}
    for name in ("smolvla_human", "smolvla_recovery"):
        curve = train_curve(D / f"g1_vla/train/{name}.log")
        if curve:
            rep["training"][name] = curve
    rep["vla_eval"] = {}
    for p in sorted((D / "g1_vla/eval").glob("*/summary.json")):
        rep["vla_eval"][p.parent.name] = {
            "summary": jload(p),
            "episodes": jsonl(p.parent / "episodes.jsonl"),
        }
    rep["vla_videos"] = []
    best = D / "g1_vla/eval/ckpt10k_n50"
    for r in jsonl(best / "episodes.jsonl"):
        vid = best / f"seed{r['seed']}.mp4"
        if vid.exists() and len(rep["vla_videos"]) < 3:
            name = f"vla10k_seed{r['seed']}.mp4"
            shutil.copy(vid, assets / name)
            verdict = (
                "bowl on the plate"
                if r["success"]
                else "missed grasp"
                if not r["events"]
                else "not on the plate"
            )
            rep["vla_videos"].append(
                {
                    "file": name,
                    "caption": f"SmolVLA 10k, held-out layout {r['seed']}: "
                    f"{verdict} ({100 * r['bowl_to_plate_xy_m']:.1f} cm from the plate centre)",
                }
            )
    rep["monitor"] = {}
    for name in sorted(
        {p.parent.name for p in (D / "g1_monitor").glob("*/fit.json")}
        | {p.parent.name for p in (D / "g1_monitor").glob("*/summary.json")}
    ):
        meta = (jload(D / "g1_monitor" / name / "model.json") or {}).get("meta", {})
        rep["monitor"][name] = {
            "cal_runs": len(meta.get("cal_runs", [])) or None,
            "fit": jload(D / "g1_monitor" / name / "fit.json"),
            "summary": jload(D / "g1_monitor" / name / "summary.json"),
            "rows": jsonl(D / "g1_monitor" / name / "score.jsonl"),
        }
    rep["bump_map"] = bump_map()
    # vla5k cells were preliminary (mixed check versions) and are left out
    cells = [p.parent for p in sorted((D / "g1_deploy").glob("*/summary.json"))]
    cells = [c for c in cells if not c.name.startswith("vla5k")]
    rep["deploy"] = {c.name: jload(c / "summary.json") for c in cells}
    rep["deploy_rows"] = {c.name: jsonl(c / "rows.jsonl") for c in cells}
    sc = args.showcase
    if (sc / "bt_log.json").exists():
        log = jload(sc / "bt_log.json")
        rep["showcase"] = {
            "tree": jload(sc / "tree.json"),
            "timeline": log["timeline"],
            "events": log["events"],
            "status": log["status"],
            "truth_final": log["truth_final"],
            "robot_seconds": log["robot_seconds"],
            "config": {
                k: log.get(k) for k in ("main", "recovery", "disturb", "seed", "vla", "monitor")
            },
            "tree_xml": (sc / "tree.xml").read_text(encoding="utf-8"),
        }
        twins = []
        for snap in sorted(sc.glob("twin_*")):
            tj = jload(snap / "twin.json")
            if not tj:
                continue
            cl = tj["clouds"]
            twins.append(
                {
                    "name": snap.name,
                    "state": tj["state"],
                    "truth": tj["truth_eval_only"],
                    "bowl": cl.get("bowl", [])[::3],
                    "plate": cl.get("plate", [])[::4],
                    "scene": cl.get("scene", [])[::4],
                    "scene_rgb": cl.get("scene_rgb", [])[::4],
                }
            )
            for img in ("rgb", "depth"):
                if (snap / f"{img}.png").exists():
                    shutil.copy(snap / f"{img}.png", assets / f"{snap.name}_{img}.png")
        rep["showcase"]["twins"] = twins
        for vid in ("run.mp4", "head.mp4"):
            if (sc / vid).exists():
                shutil.copy(sc / vid, assets / f"showcase_{vid}")
        sheet = contact_sheet(sc / "run.mp4", 8, width=480, rows=2)
        if sheet is not None:
            iio.imwrite(assets / "showcase_sheet.png", sheet)
    for name, vid in (("walk", D / "g1_stations/walk02/walk.mp4"),):
        if vid.exists():
            sheet = contact_sheet(vid, 6)
            iio.imwrite(assets / f"{name}_sheet.png", sheet)
    (args.out / "report_data.json").write_text(json.dumps(rep), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in rep.items()}))


if __name__ == "__main__":
    main()
