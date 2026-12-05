"""Where GRAFT finds its outside files. Every location can be overridden by an environment variable.

    GRAFT_DATA            runs, tree library, recoveries, ledgers  (<repo>/data)
    GRAFT_UNITREE_RL_GYM  G1 robot model and walking policy        (third_party/unitree_rl_gym)
    GRAFT_LIBERO_ASSETS   object meshes: bowl, plate, pack items   (third_party/libero_assets)
    GRAFT_SKILLWATCH      optional runtime monitor, its src folder (not used)

`uv run python -m graft.assets fetch` downloads the object meshes from upstream LIBERO.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"


def _env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


DATA = _env("GRAFT_DATA", ROOT / "data")
UNITREE_RL_GYM = _env("GRAFT_UNITREE_RL_GYM", THIRD_PARTY / "unitree_rl_gym")
LIBERO_ASSETS = _env("GRAFT_LIBERO_ASSETS", THIRD_PARTY / "libero_assets")
SCANNED_OBJECTS = LIBERO_ASSETS / "stable_scanned_objects"  # bowl, plate
HOPE_OBJECTS = LIBERO_ASSETS / "stable_hope_objects"  # pack items
SKILLWATCH = os.environ.get("GRAFT_SKILLWATCH")  # optional, see monitor.py
