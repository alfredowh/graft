"""Per-phase wrist motion of the scripted bowl program: how far the hand turns, how far it lags the
commanded orientation, and how far each arm joint travels. A hand that "spins" shows up as a turn
much larger than needed (grip D is ~172 deg from fingers down) or a large lag.

    MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.motion_check --grip wall_normal \
        --seeds 1000 1001 1002
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.spatial.transform import Rotation
from tools.g1 import experts as E
from tools.g1 import sim as S


def _deg(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(A.T @ B).as_rotvec())))


def check(seed: int, grip: str) -> dict:
    S.GRIP = grip
    st = S.Station(S.Layout.sample(np.random.default_rng(seed)), render=False)
    pol = E.CodePolicy(st)
    prev_R, prev_q = st.tcp_pose()[1], st.data.qpos[st.arm_q].copy()
    phases: dict[str, dict] = {}
    for a, phase in pol.actions():
        st.step(a)
        R, q = st.tcp_pose()[1], st.data.qpos[st.arm_q].copy()
        s = phases.setdefault(phase, {"steps": 0, "turn": 0.0, "lag": 0.0, "dq": np.zeros(7)})
        s["steps"] += 1
        s["turn"] += _deg(prev_R, R)
        s["lag"] = max(s["lag"], _deg(R, S.from_rot6d(a[3:9])))
        s["dq"] += np.abs(q - prev_q)
        prev_R, prev_q = R, q
    return {"phases": phases, "truth": st.success(), "grip_vs_down": _deg(st.grasp_rot, pol.R_grip)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--grip", default="wall_normal", choices=sorted(S.GRIPS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1000])
    args = ap.parse_args()
    joints = " ".join(n.replace("right_", "").replace("_joint", "")[:8] for n in S.RIGHT_ARM)
    for seed in args.seeds:
        r = check(seed, args.grip)
        print(f"seed {seed}  grip {args.grip}  grip vs fingers down {r['grip_vs_down']:.0f} deg")
        print(f"  {'phase':12s} steps  turn(deg)  max lag(deg)  joint travel(deg): {joints}")
        for ph, s in r["phases"].items():
            dq = " ".join(f"{v:8.0f}" for v in np.degrees(s["dq"]))
            print(f"  {ph:12s} {s['steps']:5d} {s['turn']:9.0f} {s['lag']:12.0f}      {dq}")
        t = r["truth"]
        print(f"  success {t['success']}  bowl to plate {t['bowl_to_plate_xy_m'] * 100:.1f} cm")


if __name__ == "__main__":
    main()
