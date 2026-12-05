"""Collect fresh LIBERO episodes of one released program, nominal and perturbed, to test the
monitor.

Dev script; needs an ANTS checkout with ASPIRE, `tools/aspire_launch.py`,
`dev/curobo/replay_attach.py` (base spec, attach handling) and the SAM 3, PyRoki and cuRobo services
up. Costs no model tokens.

Runs one episode at a time (the cuRobo service has one global attach file). Each condition merges
launcher perturbation keys into the base spec; `scale` multiplies the scene's own factors. Seeds
default to ASPIRE held-out seeds: the monitor is only *evaluated* on them, never fitted.

    uv run python scripts/collect_libero.py --ants-root .. --out ../data/skillwatch/libero_heldout \
        --program ../data/runs/curobo/exp10/nodemo/nodemo/sample0/program_attempt3.py \
        --seeds 1,2,3,4,5

Writes `<out>/<condition>/s<seed>/` with spec.json, launch.log, result.json and the ASPIRE run in
run/. An existing result.json is kept (resume by re-running the same command).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import subprocess
import time
from pathlib import Path

CONDITIONS: dict[str, dict] = {
    "nominal": {},
    "pose": {"pose": {"offsets_m": {"akita_black_bowl_1_joint0": [0.06, -0.05]}}},
    "pose_far": {"pose": {"offsets_m": {"akita_black_bowl_1_joint0": [0.10, -0.08]}}},
    "slip": {"physics": {"friction_scale": 0.3, "mass_scale": 3.0, "bodies": ["akita_black_bowl"]}},
    "slip_hard": {
        "physics": {"friction_scale": 0.15, "mass_scale": 5.0, "bodies": ["akita_black_bowl"]}
    },
    "big": {"scale": {"bodies": {"akita_black_bowl_1_main": 1.3}}},
    "small": {"scale": {"bodies": {"akita_black_bowl_1_main": 0.75}}},
}


def load_replay(ants: Path):
    path = ants / "dev" / "curobo" / "replay_attach.py"
    spec = importlib.util.spec_from_file_location("replay_attach", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def merge(spec: dict, perturb: dict) -> dict:
    out = copy.deepcopy(spec)
    for key, val in perturb.items():
        if key == "scale":
            bodies = out.setdefault("scale", {}).setdefault("bodies", {})
            for body, f in val.get("bodies", {}).items():
                bodies[body] = round(bodies.get(body, 1.0) * f, 4)
        else:
            out[key] = copy.deepcopy(val)
    return out


# monitor cameras (sensors for skillwatch, never seen by the program): the two cameras ASPIRE
# already records, four scene cameras and an oblique overhead view in the unused galleryview slot
MONITOR_CAMERAS = {
    "cameras": ["agentview", "robot0_eye_in_hand", "robot0_robotview", "sideview", "frontview",
                "birdview", "overhead"],
    "every": 10,
    "width": 256,
    "height": 256,
    "add": {"overhead": {"slot": "galleryview", "pos": [0.15, 0.45, 1.45],
                         "target": [-0.12, 0.04, 0.95], "fovy": 50}},
}  # fmt: skip


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ants-root", type=Path, required=True)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", default="1,2,3,4,5", help="ASPIRE seeds (held-out 1-50 by default)")
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--timeout-s", type=int, default=900)
    p.add_argument(
        "--monitor-cameras",
        action="store_true",
        help="also record the monitor cameras (RGB-D, 2 Hz) into <run>/monitor",
    )
    a = p.parse_args()
    ants = a.ants_root.resolve()
    ra = load_replay(ants)
    program = a.program.resolve()
    out_root = a.out.resolve()
    seeds = [int(s) for s in a.seeds.split(",") if s]
    for cond in [c for c in a.conditions.split(",") if c]:
        for seed in seeds:
            out = out_root / cond / f"s{seed}"
            if (out / "result.json").exists():
                print(f"skip {cond} s{seed} (done)", flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            base = ra.make_spec(ra.SAM3_SPEC, out, "attach")
            spec = merge(json.loads(base.read_text(encoding="utf-8")), CONDITIONS[cond])
            if a.monitor_cameras:
                spec["monitor_cameras"] = {**MONITOR_CAMERAS, "dir": str(out / "monitor")}
            base.write_text(json.dumps(spec, indent=1), encoding="utf-8")
            ra.GLOBAL_ATTACH.write_text(json.dumps({"spheres": []}), encoding="utf-8")
            cmd = [
                str(ra.ASPIRE_PY),
                str(ra.LAUNCHER),
                str(base),
                "--",
                "run",
                "--benchmark",
                "libero-pro",
                "--suite",
                "libero_goal_swap",
                "--task-id",
                "8",
                "--seed",
                str(seed),
                "--init-mode",
                "seeded",
                "--program",
                str(program),
                "--output-root",
                str(out / "run"),
                "--max-steps",
                "2000",
                "--camera-width",
                "800",
                "--camera-height",
                "512",
            ]
            t0 = time.time()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=ants / "ASPIRE",
                    capture_output=True,
                    text=True,
                    timeout=a.timeout_s,
                    env=ra.aspire_env(),
                )
                (out / "launch.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
            result = {
                "condition": cond,
                "seed": seed,
                "exit": code,
                "wall_s": round(time.time() - t0, 1),
                "perturbation": CONDITIONS[cond],
            }
            result.update(ra.summarise(out / "run"))
            (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(json.dumps(result), flush=True)
    ra.GLOBAL_ATTACH.write_text(json.dumps({"spheres": []}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
