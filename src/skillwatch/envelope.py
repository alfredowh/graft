"""L2: deviation from the nominal envelope, fitted on successful runs of one released program.

At the end of every primitive call the layer reads a small feature vector (gripper opening,
end-effector position, call duration, peak joint speed) and scores its Mahalanobis distance from
what successful runs looked like at the same call (`<tool>#<k>`). The alarm threshold comes from
split conformal prediction on held-back successful runs: the score of a calibration run is the
largest distance over its calls, so a new successful run raises a false alarm with probability at
most `alpha` (exchangeability assumed). Only successes are used, so no failure data is needed.

The same fit also stores per-call duration statistics that L1 uses for timeouts.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from skillwatch.monitor import Alarm, Layer, State
from skillwatch.trace import Call, Episode, Step, call_keys

FEATURES = ("gripper", "ee_x", "ee_y", "ee_z", "duration", "peak_qd")
STD_FLOOR = np.array([0.01, 0.005, 0.005, 0.005, 0.1, 0.02])  # units of each feature
SKIP_TOOLS = frozenset(
    {"get_robot_state", "get_task_context", "localize_object", "generate_grasps", "select_grasp"}
)


def call_features(call: Call, steps: list[Step], fallback: Step | None) -> np.ndarray | None:
    last = steps[-1] if steps else fallback
    if last is None or len(last.ee_pos) != 3:
        return None
    dur = (call.t_end or 0.0) - (call.t_start or 0.0)
    peak = max((max((abs(v) for v in s.qd), default=0.0) for s in steps), default=0.0)
    grip = last.gripper if last.gripper is not None else 0.0
    return np.array([grip, *last.ee_pos, dur, peak], dtype=float)


def episode_features(ep: Episode) -> dict[str, np.ndarray]:
    """Features per call key for a logged episode (same windows the streaming layer sees)."""
    out: dict[str, np.ndarray] = {}
    steps = ep.steps
    i = 0
    prev: Step | None = None
    for call, key in zip(ep.calls, call_keys(ep.calls)):
        ts = call.t_start if call.t_start is not None else 0.0
        te = call.t_end if call.t_end is not None else ts
        while i < len(steps) and steps[i].t <= ts:
            prev = steps[i]
            i += 1
        window = []
        j = i
        while j < len(steps) and steps[j].t <= te:
            window.append(steps[j])
            j += 1
        if call.tool not in SKIP_TOOLS:
            f = call_features(call, window, prev)
            if f is not None:
                out[key] = f
    return out


@dataclass
class KeyModel:
    mean: np.ndarray
    std: np.ndarray
    inv: np.ndarray  # inverse of the shrunk correlation matrix
    n: int

    def score(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        z = (x - self.mean) / self.std
        return float(z @ self.inv @ z), z


@dataclass
class NominalModel:
    keys: dict[str, KeyModel]
    durations: dict[str, dict[str, float]]  # key -> {max, mean, n}
    threshold: float
    alpha: float
    program_sha: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        successes: list[Episode],
        alpha: float = 0.05,
        cal_fraction: float = 0.5,
        shrink: float = 0.5,
        min_samples: int = 5,
    ) -> NominalModel:
        """Fit on part of the successful runs, calibrate the threshold on the rest."""
        if not successes:
            raise ValueError("need successful runs to fit a nominal model")

        def h(ep: Episode) -> float:
            return int(hashlib.sha256(ep.id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

        fit_eps = [e for e in successes if h(e) >= cal_fraction]
        cal_eps = [e for e in successes if h(e) < cal_fraction]
        if not fit_eps or not cal_eps:
            raise ValueError(f"split left fit={len(fit_eps)} cal={len(cal_eps)} runs")
        per_key: dict[str, list[np.ndarray]] = {}
        durs: dict[str, list[float]] = {}
        for ep in fit_eps:
            for key, f in episode_features(ep).items():
                per_key.setdefault(key, []).append(f)
            for call, key in zip(ep.calls, call_keys(ep.calls)):
                if call.tool not in SKIP_TOOLS:
                    dur = (call.t_end or 0.0) - (call.t_start or 0.0)
                    durs.setdefault(key, []).append(float(dur))
        keys: dict[str, KeyModel] = {}
        for key, rows in per_key.items():
            if len(rows) < min_samples:
                continue
            x = np.stack(rows)
            mean = x.mean(0)
            std = np.maximum(x.std(0, ddof=1), STD_FLOOR)
            z = (x - mean) / std
            corr = (z.T @ z) / (len(rows) - 1)  # std is floored, so this is bounded
            np.fill_diagonal(corr, 1.0)
            sigma = (1 - shrink) * corr + shrink * np.eye(len(FEATURES))
            keys[key] = KeyModel(mean, std, np.linalg.inv(sigma), len(rows))
        model = cls(
            keys=keys,
            durations={
                k: {"max": max(v), "mean": sum(v) / len(v), "n": len(v)} for k, v in durs.items()
            },
            threshold=math.inf,
            alpha=alpha,
            program_sha=successes[0].program_sha,
        )
        scores = sorted(model.episode_score(e) for e in cal_eps)
        n = len(scores)
        rank = math.ceil((n + 1) * (1 - alpha))
        model.threshold = scores[rank - 1] if rank <= n else math.inf
        model.meta = {
            "features": list(FEATURES),
            "fit_runs": [e.id for e in fit_eps],
            "cal_runs": [e.id for e in cal_eps],
            "cal_scores": scores,
            "shrink": shrink,
            "min_samples": min_samples,
            "conformal_rank": rank,
            "note": "threshold is inf when the calibration set is too small for alpha"
            if rank > n
            else "",
        }
        return model

    def episode_score(self, ep: Episode) -> float:
        best = 0.0
        for key, f in episode_features(ep).items():
            if key in self.keys:
                best = max(best, self.keys[key].score(f)[0])
        return best

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "skillwatch.nominal/v1",
            "program_sha": self.program_sha,
            "alpha": self.alpha,
            "threshold": None if math.isinf(self.threshold) else self.threshold,
            "keys": {
                k: {"mean": m.mean.tolist(), "std": m.std.tolist(), "inv": m.inv.tolist(), "n": m.n}
                for k, m in self.keys.items()
            },
            "durations": self.durations,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NominalModel:
        keys = {
            k: KeyModel(np.array(v["mean"]), np.array(v["std"]), np.array(v["inv"]), v["n"])
            for k, v in d["keys"].items()
        }
        thr = d.get("threshold")
        return cls(
            keys=keys,
            durations=d.get("durations", {}),
            threshold=math.inf if thr is None else float(thr),
            alpha=d["alpha"],
            program_sha=d.get("program_sha"),
            meta=d.get("meta", {}),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> NominalModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class EnvelopeLayer(Layer):
    name = "L2"

    def __init__(self, model: NominalModel, severity: str = "warn"):
        self.model = model
        self.severity = severity

    def on_call_end(self, call: Call, key: str, state: State) -> list[Alarm]:
        km = self.model.keys.get(key)
        if km is None or call.tool in SKIP_TOOLS:
            return []
        f = call_features(call, state.steps_in_call, state.last_step)
        if f is None:
            return []
        score, z = km.score(f)
        if score <= self.model.threshold:
            return []
        worst = int(np.argmax(np.abs(z)))
        return [
            Alarm(
                self.name,
                "envelope",
                self.severity,
                state.t,
                f"{key}: {FEATURES[worst]} is {z[worst]:+.1f} sd from nominal "
                f"(score {score:.1f} > {self.model.threshold:.1f})",
                key=key,
                detail={
                    "score": score,
                    "threshold": self.model.threshold,
                    "z": dict(zip(FEATURES, (round(float(v), 2) for v in z))),
                },
            )
        ]
