"""Export the logged G1 residual-RL results as JSON datasets for the results page.

Reads only logged runs under data/g1_rl/gripd/ and the benchmark numbers recorded in the dev note
docs/dev/humanoid_poc/research/2026-11-28-3dws-laptop-trial.md (copied below with their source).
Each output file is {"rows": [...], "meta": [...]} and carries this script's text.

    uv run python -m dev.rl.results_export --out data/g1_rl/gripd/artifact
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path("data/g1_rl/gripd")  # every run here uses grip D (palm-down top pinch)
RL_SEEDS = range(4)
# (label shown on the page, run folder with episodes.jsonl, what it is)
EVALS = [
    ("SmolVLA alone", "base_eval", "frozen grip-D SmolVLA, zero residual"),
    *(
        (f"SmolVLA + residual (seed {s})", f"td3_s{s}/eval", f"TD3 residual, RL seed {s}")
        for s in RL_SEEDS
    ),
]
# the same policy evaluated twice (replay noise) and RL seed 1 during its training
CHECKS = [
    ("SmolVLA alone, run 1", "base_eval"),
    ("SmolVLA alone, run 2", "base_eval_repeat"),
    ("Residual seed 0, run 1", "td3_s0/eval"),
    ("Residual seed 0, run 2", "td3_s0/eval_repeat"),
    *(
        (f"Residual seed 1 at {k // 1000}k steps", f"td3_s1/eval_{k}")
        for k in range(10000, 60000, 10000)
    ),
    ("Residual seed 1 at 60k steps", "td3_s1/eval"),
]
TRAIN = [(f"seed {s}", f"td3_s{s}") for s in RL_SEEDS]
# Measured on 2026-11-28 on the RTX A5500 laptop (dev/rl/bench.py and the 3dws trial).
THROUGHPUT = [
    ("SmolVLA forward pass, one 50-step chunk", 198.47),
    ("Control step, physics only", 15.29),
    ("SmolVLA queued action, incl. unused render", 11.85),
    ("Render head + wrist camera", 2.73),
]
WS_COLS = ("task", "mode", "step_ms", "decode_ms", "render_ms", "fps", "gpu_gb")
WORLDSIM = [
    ("box", "reference", 47.5, 246.8, 6.6, 3.3, 2.04),
    ("pusht", "reference", 26.3, 124.0, 5.2, 6.4, 1.13),
    ("box", "fast", 21.1, 56.5, 5.7, 12.0, 1.13),
    ("pusht", "fast", 11.0, 33.3, 4.0, 20.7, 0.74),
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "artifact")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    code = {
        "label": "results_export.py",
        "value": Path(__file__).read_text(encoding="utf-8"),
        "type": "code",
        "lang": "python",
    }

    evals, fails = [], []
    for label, run, what in EVALS:
        eps = read(ROOT / run / "episodes.jsonl")
        if not eps:
            continue
        n, k = len(eps), sum(e["success"] for e in eps)
        lo, hi = wilson(k, n)
        never = sum(not e["grasped_once"] for e in eps)
        evals.append(
            {
                "arm": label,
                "what": what,
                "episodes": n,
                "successes": k,
                "success_pct": round(100 * k / n, 1),
                "ci_low_pct": round(100 * lo, 1),
                "ci_high_pct": round(100 * hi, 1),
                "run": str(ROOT / run),
            }
        )
        fails.append(
            {
                "arm": label,
                "episodes": n,
                "succeeded": k,
                "never_grasped": never,
                "grasped_not_placed": n - k - never,
            }
        )

    paired, base = (
        [],
        {e["seed"]: e["success"] for e in read(ROOT / EVALS[0][1] / "episodes.jsonl")},
    )
    names = {
        (0, 1): "Fixed by the residual",
        (1, 0): "Broken by the residual",
        (1, 1): "Both succeed",
        (0, 0): "Both fail",
    }
    for label, run, _ in EVALS[1:]:
        eps = [e for e in read(ROOT / run / "episodes.jsonl") if e["seed"] in base]
        if len(eps) != len(base):  # only finished evaluations on the same layouts
            continue
        for key, name in names.items():
            paired.append(
                {
                    "arm": label,
                    "outcome": name,
                    "layouts": sum((int(base[e["seed"]]), int(e["success"])) == key for e in eps),
                }
            )

    checks = []
    for label, run in CHECKS:
        eps = read(ROOT / run / "episodes.jsonl")
        if eps:
            checks.append(
                {"run": label, "episodes": len(eps), "successes": sum(e["success"] for e in eps)}
            )

    train = []
    for label, run in TRAIN:
        eps = read(ROOT / run / "episodes.jsonl")
        for i, e in enumerate(eps):
            w = eps[max(0, i - 29) : i + 1]
            train.append(
                {
                    "run": label,
                    "episode": e["episode"],
                    "step": e["step"],
                    "success": int(e["success"]),
                    "return": e["return"],
                    "success_last30_pct": round(100 * sum(x["success"] for x in w) / len(w), 1),
                    "updating": int(e["q_loss"] is not None),
                }
            )

    files = {
        "eval.json": (
            evals,
            [
                {
                    "label": "Input",
                    "value": "data/g1_rl/gripd/*/episodes.jsonl (held-out layout seeds 1000-1099)",
                },
                {"label": "Interval", "value": "Wilson 95%"},
            ],
        ),
        "failures.json": (
            fails,
            [{"label": "Input", "value": "data/g1_rl/gripd/*/episodes.jsonl"}],
        ),
        "paired.json": (
            paired,
            [
                {
                    "label": "Input",
                    "value": "data/g1_rl/gripd/*/episodes.jsonl, same layout seed in both runs",
                }
            ],
        ),
        "checks.json": (checks, [{"label": "Input", "value": f"{ROOT}/*/episodes.jsonl"}]),
        "train.json": (
            train,
            [
                {
                    "label": "Input",
                    "value": "data/g1_rl/gripd/td3_s*/episodes.jsonl (layout seeds 20000+)",
                }
            ],
        ),
        "throughput.json": (
            [{"item": a, "ms": b} for a, b in THROUGHPUT],
            [{"label": "Input", "value": "dev/rl/bench.py on the RTX A5500 laptop, 2026-11-28"}],
        ),
        "worldsim.json": (
            [dict(zip(WS_COLS, r, strict=True)) for r in WORLDSIM],
            [
                {
                    "label": "Input",
                    "value": "100-step rollouts of the released 3d-world-simulator checkpoints, "
                    "RTX A5500 laptop, 2026-11-28",
                }
            ],
        ),
    }
    for name, (rows, meta) in files.items():
        (args.out / name).write_text(
            json.dumps({"rows": rows, "meta": [code, *meta]}), encoding="utf-8"
        )
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
