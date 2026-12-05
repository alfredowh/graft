"""Train or evaluate the TCP-position residual on the frozen SmolVLA (G1 bowl-to-plate).

    # base policy alone (zero residual) on held-out layouts
    MUJOCO_GL=egl uv run python -m dev.rl.run eval --seeds 1000-1099 \
        --out data/g1_rl/gripd/base_eval
    # train (layout seeds 20000+, never the VLA's demo seeds 0-299 or the held-out 1000-1099)
    MUJOCO_GL=egl uv run python -m dev.rl.run train --steps 60000 \
        --out data/g1_rl/gripd/td3_s0 --seed 0
    # evaluate a trained residual on the same held-out layouts
    MUJOCO_GL=egl uv run python -m dev.rl.run eval --seeds 1000-1099 \
        --actor data/g1_rl/gripd/td3_s0/actor.pt --out data/g1_rl/gripd/td3_s0/eval

Everything is logged as JSON lines under --out (config.json, episodes.jsonl, summary.json).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from dev.rl import env as E
from dev.rl.td3 import TD3, Buffer
from graft.collect import parse_range
from graft.vla import VLAPolicy

POLICY = "data/g1_rl/gripd/smolvla/checkpoints/010000/pretrained_model"  # grip-D SmolVLA


def rollout(env: E.ResidualEnv, seed: int, act) -> dict:
    (o, _), done, ret, mag = env.reset(seed), False, 0.0, []
    t0 = time.time()
    while not done:
        a = act(o)
        mag.append(float(np.abs(a).mean()))
        (o, _), r, term, trunc, info = env.step(a)
        ret, done = ret + r, term or trunc
    return {
        "seed": seed,
        **info,
        "return": round(ret, 3),
        "residual_mean_abs": round(float(np.mean(mag)), 4),
        "events": [e for _, e in env.events],
        "seconds": round(time.time() - t0, 1),
    }


def evaluate(env: E.ResidualEnv, seeds: list[int], act, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for s in seeds:
            recs.append(rollout(env, s, act))
            f.write(json.dumps(recs[-1]) + "\n")
            f.flush()
    n, k = len(recs), sum(r["success"] for r in recs)
    summary = {
        "episodes": n,
        "success": k,
        "success_rate": round(k / n, 3),
        "grasped_once": sum(r["grasped_once"] for r in recs),
        "mean_steps": round(float(np.mean([r["steps"] for r in recs])), 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("train", "eval"))
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="1000-1099", help="eval: held-out layout seeds")
    ap.add_argument(
        "--actor", type=Path, default=None, help="eval: trained residual (default: zero residual)"
    )
    ap.add_argument("--steps", type=int, default=60000, help="train: environment steps")
    ap.add_argument(
        "--warmup",
        type=int,
        default=5000,
        help="train: steps with noise around zero residual before updates",
    )
    ap.add_argument(
        "--noise",
        type=float,
        default=0.2,
        help="train: exploration noise (fraction of the residual bound)",
    )
    ap.add_argument("--seed", type=int, default=0, help="train: RL seed")
    ap.add_argument("--first-layout-seed", type=int, default=20000)
    ap.add_argument("--residual-m", type=float, default=0.03)
    ap.add_argument("--save-every", type=int, default=10000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = E.EnvConfig(residual_m=args.residual_m)
    env = E.ResidualEnv(VLAPolicy(args.policy), cfg)
    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "env": asdict(cfg),
        "object_pose_source": "simulator ground truth",
        "obs_dim": E.OBS_DIM,
    }
    (args.out / "config.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    if args.mode == "eval":
        if args.actor:
            agent = TD3(E.OBS_DIM, E.CRITIC_EXTRA, E.ACT_DIM)
            agent.actor.load_state_dict(torch.load(args.actor, map_location="cuda"))
            act = lambda o: agent.act_np(o)  # noqa: E731
        else:
            act = lambda o: np.zeros(E.ACT_DIM)  # noqa: E731
        print(json.dumps(evaluate(env, parse_range(args.seeds), act, args.out)))
        return

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    agent, buf = (
        TD3(E.OBS_DIM, E.CRITIC_EXTRA, E.ACT_DIM),
        Buffer(E.OBS_DIM, E.CRITIC_EXTRA, E.ACT_DIM),
    )
    step, ep, t0, recent = 0, 0, time.time(), []
    log = (args.out / "episodes.jsonl").open("a", encoding="utf-8")
    while step < args.steps:
        (o, e), done, ret = env.reset(args.first_layout_seed + 1000 * args.seed + ep), False, 0.0
        np.random.seed(
            args.seed * 1_000_003 + ep
        )  # reset() seeds torch; keep exploration noise varied
        losses = []
        while not done:
            a = (
                agent.act_np(o, args.noise)
                if step >= args.warmup
                else np.clip(args.noise * np.random.randn(E.ACT_DIM), -1, 1)
            )
            (o2, e2), r, term, trunc, info = env.step(a)
            buf.add(o, e, a, r, o2, e2, float(term))
            o, e, ret, done, step = o2, e2, ret + r, term or trunc, step + 1
            if step >= args.warmup:
                losses.append(agent.update(buf)["q_loss"])
            if step % args.save_every == 0:
                torch.save(agent.actor.state_dict(), args.out / f"actor_{step}.pt")
        ep += 1
        recent = (recent + [info["success"]])[-50:]
        rec = {
            "episode": ep,
            "step": step,
            **info,
            "return": round(ret, 3),
            "q_loss": round(float(np.mean(losses)), 4) if losses else None,
            "success_last50": round(float(np.mean(recent)), 3),
            "elapsed_s": round(time.time() - t0),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if ep % 10 == 0:
            print(json.dumps(rec), flush=True)
    torch.save(agent.actor.state_dict(), args.out / "actor.pt")
    torch.save({"q1": agent.q1.state_dict(), "q2": agent.q2.state_dict()}, args.out / "critic.pt")


if __name__ == "__main__":
    main()
