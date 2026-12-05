"""L2: deviation from the nominal envelope, fitted on successful runs of one released program.

At the end of every primitive call the layer reads a small feature vector (gripper opening,
end-effector position, call duration, peak joint speed) and scores its Mahalanobis distance from
what successful runs looked like at the same call (`<tool>#<k>`). The alarm threshold comes from
split conformal prediction on held-back successful runs: the score of a calibration run is the
largest distance over its calls, so a new successful run raises a false alarm with probability at
most `alpha` (exchangeability assumed). Only successes are used, so no failure data is needed.

The same fit also stores per-call duration statistics that L1 uses for timeouts.

Model v2 options (both stored in the model, both off for models fitted before them):
- `skip_failed`: a call that returned not-ok is neither fitted nor scored (L1 logs it; the program
  handles it), and it does not advance the call counter, so the retry lines up with nominal.
- `in_call`: during a motion call the gripper reading is checked at every step against its spread
  in successful runs (largest |z| over the run, with its own conformal threshold), so a dropped
  object is flagged mid-motion, not at the end of the call.
- `retry_threshold` (with skip_failed): the largest number of times one call key failed in a
  successful run, as a conformal threshold. Skipping failed calls hides a program stuck in a
  retry loop from the envelope; L1 reads this threshold to flag one (check `retry_budget`).
The alpha is split evenly over the fitted checks (envelope, in-call, retries), so the combined
false-alarm rate on a new successful run stays at most alpha (union bound).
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
from skillwatch.trace import ANCHOR_TOOLS, Call, Episode, Step, call_keys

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


def call_windows(ep: Episode, skip_failed: bool = False):
    """(call, key, steps inside the call, last step before it) for every call, in order."""
    steps = ep.steps
    i = 0
    prev: Step | None = None
    for call, key in zip(ep.calls, call_keys(ep.calls, skip_failed)):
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
        yield call, key, window, prev


def scored(call: Call, skip_failed: bool) -> bool:
    return call.tool not in SKIP_TOOLS and not (skip_failed and call.ok is False)


def episode_features(ep: Episode, skip_failed: bool = False) -> dict[str, np.ndarray]:
    """Features per call key for a logged episode (same windows the streaming layer sees)."""
    out: dict[str, np.ndarray] = {}
    for call, key, window, prev in call_windows(ep, skip_failed):
        if scored(call, skip_failed):
            f = call_features(call, window, prev)
            if f is not None:
                out[key] = f
    return out


def max_retries(ep: Episode) -> int:
    """Largest number of failed calls sharing one key (skip_failed keys) in the episode."""
    counts: dict[str, int] = {}
    for call, key in zip(ep.calls, call_keys(ep.calls, True)):
        if call.ok is False and call.tool not in SKIP_TOOLS:
            counts[key] = counts.get(key, 0) + 1
    return max(counts.values(), default=0)


def in_call_tracked(call: Call, skip_failed: bool) -> bool:
    """Motion calls only: the gripper should hold still during them."""
    return call.tool not in ANCHOR_TOOLS and scored(call, skip_failed)


def episode_grippers(ep: Episode, skip_failed: bool = False) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for call, key, window, _ in call_windows(ep, skip_failed):
        if in_call_tracked(call, skip_failed):
            g = [s.gripper for s in window if s.gripper is not None]
            if g:
                out[key] = g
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
    grip: dict[str, tuple[float, float]] = field(default_factory=dict)  # key -> (mean, std)
    step_threshold: float = math.inf
    skip_failed: bool = False
    retry_threshold: float = math.inf

    @classmethod
    def fit(
        cls,
        successes: list[Episode],
        alpha: float = 0.05,
        cal_fraction: float = 0.5,
        shrink: float = 0.5,
        min_samples: int = 5,
        skip_failed: bool = True,
        in_call: bool = True,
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
        grips: dict[str, list[list[float]]] = {}
        for ep in fit_eps:
            for key, f in episode_features(ep, skip_failed).items():
                per_key.setdefault(key, []).append(f)
            for key, g in episode_grippers(ep, skip_failed).items():
                grips.setdefault(key, []).append(g)
            for call, key in zip(ep.calls, call_keys(ep.calls, skip_failed)):
                if scored(call, skip_failed):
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
            skip_failed=skip_failed,
        )
        if in_call:
            for key, runs in grips.items():
                if len(runs) >= min_samples:
                    vals = np.concatenate([np.asarray(r, float) for r in runs])
                    model.grip[key] = (float(vals.mean()), max(float(vals.std()), STD_FLOOR[0]))
        a_each = alpha / (1 + int(in_call) + int(skip_failed))

        def conformal(scores: list[float]) -> tuple[float, int]:
            r = math.ceil((len(scores) + 1) * (1 - a_each))
            return (scores[r - 1] if r <= len(scores) else math.inf), r

        scores = sorted(model.episode_score(e) for e in cal_eps)
        n = len(scores)
        model.threshold, rank = conformal(scores)
        step_scores = sorted(model.episode_step_score(e) for e in cal_eps) if in_call else []
        if in_call:
            model.step_threshold, _ = conformal(step_scores)
        retry_scores = sorted(float(max_retries(e)) for e in cal_eps) if skip_failed else []
        if skip_failed:
            model.retry_threshold, _ = conformal(retry_scores)
        model.meta = {
            "features": list(FEATURES),
            "fit_runs": [e.id for e in fit_eps],
            "cal_runs": [e.id for e in cal_eps],
            "cal_scores": scores,
            "shrink": shrink,
            "min_samples": min_samples,
            "conformal_rank": rank,
            "alpha_per_check": a_each,
            "in_call": in_call,
            "step_cal_scores": step_scores,
            "retry_cal_scores": retry_scores,
            "note": "threshold is inf when the calibration set is too small for alpha"
            if rank > n
            else "",
        }
        return model

    def episode_score(self, ep: Episode) -> float:
        best = 0.0
        for key, f in episode_features(ep, self.skip_failed).items():
            if key in self.keys:
                best = max(best, self.keys[key].score(f)[0])
        return best

    def step_z(self, key: str, gripper: float) -> float | None:
        if key not in self.grip:
            return None
        mean, std = self.grip[key]
        return abs(gripper - mean) / std

    def episode_step_score(self, ep: Episode) -> float:
        best = 0.0
        for key, g in episode_grippers(ep, self.skip_failed).items():
            for v in g:
                z = self.step_z(key, v)
                if z is not None:
                    best = max(best, z)
        return best

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "skillwatch.nominal/v2",
            "skip_failed": self.skip_failed,
            "grip": {k: list(v) for k, v in self.grip.items()},
            "step_threshold": None if math.isinf(self.step_threshold) else self.step_threshold,
            "retry_threshold": None if math.isinf(self.retry_threshold) else self.retry_threshold,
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
        sthr = d.get("step_threshold")
        rthr = d.get("retry_threshold")
        return cls(
            retry_threshold=math.inf if rthr is None else float(rthr),
            grip={k: (float(v[0]), float(v[1])) for k, v in d.get("grip", {}).items()},
            step_threshold=math.inf if sthr is None else float(sthr),
            skip_failed=bool(d.get("skip_failed", False)),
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
        self._in_call_fired: set[str] = set()

    def reset(self, state: State) -> None:
        self._in_call_fired = set()

    def on_step(self, step: Step, state: State) -> list[Alarm]:
        call, key = state.active, state.active_key
        if call is None or key is None or step.gripper is None or key in self._in_call_fired:
            return []
        if call.tool in ANCHOR_TOOLS or call.tool in SKIP_TOOLS:
            return []
        z = self.model.step_z(key, step.gripper)
        if z is None or z <= self.model.step_threshold:
            return []
        self._in_call_fired.add(key)
        mean, _ = self.model.grip[key]
        return [
            Alarm(
                self.name,
                "in_call",
                self.severity,
                step.t,
                f"{key}: gripper {step.gripper:.3f} vs nominal {mean:.3f} during the call "
                f"(|z| {z:.1f} > {self.model.step_threshold:.1f})",
                key=key,
                detail={"z": z, "threshold": self.model.step_threshold, "gripper": step.gripper},
            )
        ]

    def on_call_end(self, call: Call, key: str, state: State) -> list[Alarm]:
        km = self.model.keys.get(key)
        if km is None or not scored(call, self.model.skip_failed):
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
                    "call_ok": call.ok,
                    "z": dict(zip(FEATURES, (round(float(v), 2) for v in z))),
                },
            )
        ]
