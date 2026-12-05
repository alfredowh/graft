"""Throughput of the pieces an RL loop around the frozen SmolVLA needs, on this machine.

Measures: station build, one control step (physics only), camera rendering, one SmolVLA chunk
(forward pass) and a queued action (no forward pass). Writes a JSON line to stdout.

    MUJOCO_GL=egl uv run python -m dev.rl.bench \
        --policy data/g1_rl/gripd/smolvla/checkpoints/010000/pretrained_model
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from graft import sim as S
from graft.vla import VLAPolicy


def ms(ts: list[float]) -> float:
    return round(1000 * float(np.mean(ts)), 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()

    t0 = time.time()
    st = S.Station(S.Layout.sample(np.random.default_rng(1000)))
    build_s = time.time() - t0
    vla = VLAPolicy(args.policy)
    vla.reset()

    t_img, t_chunk, t_queue, t_step = [], [], [], []
    for i in range(args.steps):
        a = time.time()
        st.images()
        t_img.append(time.time() - a)
        n_queued = len(vla.policy._queues["action"]) if hasattr(vla.policy, "_queues") else -1
        a = time.time()
        act = vla.act(st)
        torch.cuda.synchronize()
        (t_chunk if n_queued == 0 else t_queue).append(time.time() - a)
        a = time.time()
        st.step(act)
        t_step.append(time.time() - a)
        if n_queued == 0 and i > 0:
            vla.policy.reset()  # force a new chunk every few steps to time more forward passes
        if i % 10 == 9:
            vla.policy.reset()
    out = {
        "station_build_s": round(build_s, 2),
        "render_2cams_ms": ms(t_img),
        "vla_chunk_ms": ms(t_chunk[1:] or t_chunk),
        "vla_chunk_first_ms": round(1000 * t_chunk[0], 1),
        "vla_chunks_timed": len(t_chunk),
        "vla_queued_action_ms": ms(t_queue) if t_queue else None,
        "control_step_ms": ms(t_step),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "chunk_size": vla.policy.config.chunk_size,
        "n_action_steps": vla.policy.config.n_action_steps,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
