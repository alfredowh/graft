"""Residual-RL environment around the frozen SmolVLA on the G1 bowl-to-plate station.

The base policy (SmolVLA, frozen, queried once per action chunk) proposes the 10-D Cartesian
action; the learner adds a bounded offset to the TCP position target. Nothing in `src/graft` is
changed: this wraps `Station` and `VLAPolicy`. The station uses grip D (`EnvConfig.grip`), so the
base policy must be a SmolVLA trained on grip-D demonstrations (`dev.rl.collect_grip`).

Observation (actor, 30-D): measured TCP state (10), base action (10), bowl minus TCP (3), plate
minus bowl (3), grasped flag, has-grasped flag, hand closure command, time fraction. Object
positions come from the simulator here (a pose tracker on a real robot); this is logged in the
run config as `object_pose_source`.
Critic extras (3): pinch-to-rim distance, bowl-to-plate xy distance, bowl height above plate.

Reward: potential-based shaping on the pinch-to-rim distance before the first grasp and on the
bowl-to-plate xy distance while the bowl is held, +1 at the first grasp, +5 at success, and a
small penalty on the residual size. An episode ends when the bowl has rested on the plate,
released, for 10 control steps (success) or after `max_steps` (truncation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from graft import sim as S
from graft.vla import VLAPolicy

OBS_DIM, CRITIC_EXTRA, ACT_DIM = 30, 3, 3
POS = 10.0  # metres -> roughly unit scale


@dataclass
class EnvConfig:
    residual_m: float = 0.03  # largest TCP offset per axis
    max_steps: int = 260
    shaping: float = 5.0
    grasp_bonus: float = 1.0
    success_bonus: float = 5.0
    residual_cost: float = 0.01
    success_streak: int = 10
    grip: str = "wall_normal"  # grip D, the palm-down top pinch of the deployment cell


class ResidualEnv:
    def __init__(self, vla: VLAPolicy, cfg: EnvConfig | None = None):
        self.vla, self.cfg = vla, cfg or EnvConfig()
        self.st: S.Station | None = None

    def _base_action(self) -> np.ndarray:
        """Next SmolVLA action: a forward pass only when its chunk queue is empty (no rendering
        in between)."""
        q = self.vla.policy._queues["action"]
        if len(q) == 0:
            return self.vla.act(self.st)
        with torch.inference_mode():
            return self.vla.post(q.popleft()).cpu().numpy().reshape(-1)[:10]

    def _features(self) -> tuple[np.ndarray, np.ndarray]:
        st, o = self.st, self.st.objects()
        s = st.state()
        obs = np.concatenate(
            [
                s[:3] * POS,
                s[3:10],
                self.base[:3] * POS,
                self.base[3:10],
                (o["bowl"] - s[:3]) * POS,
                (o["plate"] - o["bowl"]) * POS,
                [
                    float(st.grasped),
                    float(self.has_grasped),
                    float(self.base[9]),
                    self.t / self.cfg.max_steps,
                ],
            ]
        ).astype(np.float32)
        extra = np.array(
            [self.rim * POS, self.xy * POS, (o["bowl"][2] - o["plate"][2]) * POS], np.float32
        )
        return obs, extra

    def _measure(self) -> None:
        o = self.st.objects()
        self.rim = self.st.rim_distance()
        self.xy = float(np.linalg.norm(o["bowl"][:2] - o["plate"][:2]))

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        self.seed = seed
        torch.manual_seed(seed)  # SmolVLA samples flow noise: same seed, same base behaviour
        S.GRIP = self.cfg.grip  # the station reads it when built (start pose, grasp assist)
        self.st = S.Station(S.Layout.sample(np.random.default_rng(seed)))
        self.vla.reset()
        self.t, self.has_grasped, self.streak, self.events = 0, False, 0, []
        self._measure()
        self.base = self._base_action()
        return self._features()

    def step(self, residual: np.ndarray):
        """residual in [-1, 1]^3. Returns (obs, extra), reward, terminated, truncated, info."""
        c = self.cfg
        residual = np.clip(np.asarray(residual, np.float64), -1.0, 1.0)
        action = self.base.astype(np.float64).copy()
        action[:3] += residual * c.residual_m
        rim0, xy0, held0 = self.rim, self.xy, self.st.grasped
        info = self.st.step(action)
        self.t += 1
        self.events += [(self.t, e) for e in info.events]
        self._measure()
        r = -c.residual_cost * float(residual @ residual)
        if not self.has_grasped:
            r += c.shaping * (rim0 - self.rim)
        elif held0 and self.st.grasped:
            r += c.shaping * (xy0 - self.xy)
        if "grasp" in info.events and not self.has_grasped:
            self.has_grasped = True
            r += c.grasp_bonus
        ok = self.st.success()["success"]
        self.streak = self.streak + 1 if ok else 0
        terminated = self.streak >= c.success_streak
        truncated = (not terminated) and self.t >= c.max_steps
        if terminated:
            r += c.success_bonus
        if not (terminated or truncated):
            self.base = self._base_action()
        out = {
            "success": bool(terminated),
            "grasped_once": self.has_grasped,
            "steps": self.t,
            "xy": self.xy,
        }
        return self._features(), float(r), terminated, truncated, out
