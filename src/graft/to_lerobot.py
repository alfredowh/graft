"""Convert collected G1 episodes (tools.g1.collect) into a LeRobot dataset for SmolVLA.

Only successful episodes are kept (filtered imitation). Features: head and wrist camera
(256 x 256 video), observation.state = 10-D TCP pose + closure, action = 10-D TCP target +
closure, fps 10, task "put the bowl on the plate".

    sims/.venv-lerobot/bin/python -m tools.g1.to_lerobot --raw data/g1_vla/train_human \
        --out data/g1_vla/lerobot_human --repo-id local/g1_bowl_plate_tcp
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tools.g1 import sim as S

TASK = "put the bowl on the plate"
NAMES = ["x", "y", "z", "r11", "r21", "r31", "r12", "r22", "r32", "closure"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, nargs="+", default=[Path("data/g1_vla/train_human")])
    ap.add_argument("--out", type=Path, default=Path("data/g1_vla/lerobot_human"))
    ap.add_argument("--repo-id", default="local/g1_bowl_plate_tcp")
    ap.add_argument("--all", action="store_true", help="keep failed episodes too")
    ap.add_argument(
        "--shard", default="0/1", help="i/n: convert every n-th kept episode starting at i"
    )
    ap.add_argument(
        "--merge", type=Path, nargs="*", default=None, help="merge these shard roots into --out"
    )
    args = ap.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    if args.merge:
        from lerobot.datasets.aggregate import aggregate_datasets

        ids = [f"{args.repo_id}_{i}" for i in range(len(args.merge))]
        aggregate_datasets(ids, args.repo_id, roots=args.merge, aggr_root=args.out)
        src = [
            line
            for r in args.merge
            for line in (r / "source_episodes.jsonl").read_text("utf-8").splitlines()
            if line
        ]
        (args.out / "source_episodes.jsonl").write_text("\n".join(src) + "\n", encoding="utf-8")
        print(json.dumps({"merged": [str(r) for r in args.merge], "out": str(args.out)}))
        return
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    seen = 0
    features = {
        "observation.images.head": {
            "dtype": "video",
            "shape": (S.IMG, S.IMG, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (S.IMG, S.IMG, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {"dtype": "float32", "shape": (10,), "names": NAMES},
        "action": {"dtype": "float32", "shape": (10,), "names": NAMES},
    }
    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=S.CTRL_HZ,
        features=features,
        root=args.out,
        robot_type="unitree_g1_dex3_tcp",
        use_videos=True,
        image_writer_threads=8,
        vcodec="h264",
        streaming_encoding=True,
    )
    kept = 0
    index = []
    for raw in args.raw:
        recs = [json.loads(line) for line in (raw / "episodes.jsonl").open(encoding="utf-8")]
        for r in sorted(recs, key=lambda r: r["episode"]):
            if "skipped" in r or not (r["success"] or args.all):
                continue
            seen += 1
            if (seen - 1) % shard_n != shard_i:
                continue
            stem = raw / f"ep_{r['episode']:05d}"
            z = np.load(f"{stem}.npz")
            head = iio.imread(f"{stem}_head.mp4")
            wrist = iio.imread(f"{stem}_wrist.mp4")
            n = min(len(z["action"]), len(head), len(wrist))
            for t in range(n):
                ds.add_frame(
                    {
                        "observation.images.head": head[t],
                        "observation.images.wrist": wrist[t],
                        "observation.state": z["state"][t].astype(np.float32),
                        "action": z["action"][t].astype(np.float32),
                        "task": TASK,
                    }
                )
            ds.save_episode()
            index.append(
                {
                    "dataset_episode": kept,
                    "raw": str(raw),
                    "raw_episode": r["episode"],
                    "clip": r.get("clip"),
                    "seed": r["seed"],
                    "frames": n,
                }
            )
            kept += 1
    ds.finalize()
    (args.out / "source_episodes.jsonl").write_text(
        "\n".join(json.dumps(i) for i in index) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"episodes": kept, "frames": sum(i["frames"] for i in index), "out": str(args.out)}
        )
    )


if __name__ == "__main__":
    main()
