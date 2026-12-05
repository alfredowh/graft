"""Batch the GR1 humanoid replay (ANTS tools/hurobo_to_gr1.py, a frozen copy) over seeds.

CPU only (--no-video, no EGL), one process at a time, `nice 10`. Each run lands in
`<out>/<variant>/s<seed>/` (steps.jsonl, summary.json); finished seeds are skipped. Runs from the
ANTS root with the DexMimicGen venv:

    uv run --project skillwatch python skillwatch/scripts/run_humanoid_replay.py \
        --tool data/skillwatch/humanoid_replay/_tool/hurobo_to_gr1_562b3a57.py \
        --out data/skillwatch/humanoid_replay --variant reobserve --seeds 0-59

Variants: `reobserve` adds --reobserve-after-grasp (reads the bowl pose from simulator state after
closing, i.e. perfect perception); `openloop` does not. Both use --grasp-side right --slow 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

DEMO = "data/hurobo_e1/demos_marker_0.06/20261016_233859.npz"
VARIANTS = {
    "reobserve": ["--grasp-side", "right", "--slow", "3", "--reobserve-after-grasp"],
    "openloop": ["--grasp-side", "right", "--slow", "3"],
}


def seeds_of(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--seeds", default="0-59")
    ap.add_argument("--python", default="sims/.venv-dexmimicgen/bin/python")
    ap.add_argument("--timeout-s", type=int, default=900)
    a = ap.parse_args()
    sha = hashlib.sha256(a.tool.read_bytes()).hexdigest()[:16]
    root = a.out / a.variant
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "tool": str(a.tool),
                "tool_sha256_prefix": sha,
                "demo": DEMO,
                "flags": VARIANTS[a.variant],
                "perception": "reobserve reads sim state (perfect)"
                if a.variant == "reobserve"
                else "open loop, no re-observation",
            },
            indent=1,
        ),
        "utf-8",
    )
    for seed in seeds_of(a.seeds):
        out = root / f"s{seed}"
        if (out / "summary.json").exists():
            continue
        cmd = [
            "nice",
            "-n",
            "10",
            a.python,
            str(a.tool),
            DEMO,
            "--out",
            str(out),
            "--seed",
            str(seed),
            "--no-video",
            *VARIANTS[a.variant],
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=a.timeout_s,
                env={"MUJOCO_GL": "disable", **os.environ},
            )
            out.mkdir(parents=True, exist_ok=True)
            (out / "run.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        ok = (out / "summary.json").exists()
        succ = json.loads((out / "summary.json").read_text())["success"] if ok else None
        print(
            json.dumps(
                {
                    "variant": a.variant,
                    "seed": seed,
                    "exit": code,
                    "success": succ,
                    "wall_s": round(time.time() - t0, 1),
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
