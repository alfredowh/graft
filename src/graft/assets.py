"""Fetch the object meshes GRAFT's scenes use from upstream LIBERO (MIT), into third_party/.

Only five objects are needed (bowl, plate and three pack items), so this does a sparse, blob-less
clone of https://github.com/Lifelong-Robot-Learning/LIBERO instead of shipping meshes in the repo.

    uv run python -m graft.assets fetch     # -> third_party/libero_assets/
    uv run python -m graft.assets check     # every needed object folder is present

Already have LIBERO (or LIBERO-PRO) somewhere? Point GRAFT_LIBERO_ASSETS at its
libero/libero/assets folder instead.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from graft.paths import HOPE_OBJECTS, LIBERO_ASSETS, SCANNED_OBJECTS, THIRD_PARTY

REPO = "https://github.com/Lifelong-Robot-Learning/LIBERO.git"
ASSETS = "libero/libero/assets"
NEEDED = {
    "stable_scanned_objects": ["akita_black_bowl", "plate"],
    "stable_hope_objects": ["butter", "cream_cheese", "chocolate_pudding"],
}


def missing() -> list[str]:
    roots = {"stable_scanned_objects": SCANNED_OBJECTS, "stable_hope_objects": HOPE_OBJECTS}
    return [
        f"{group}/{name}"
        for group, names in NEEDED.items()
        for name in names
        if not (roots[group] / name / f"{name}.xml").exists()
    ]


def fetch() -> None:
    clone = THIRD_PARTY / "LIBERO"
    if not clone.exists():
        cmd = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(clone)]
        subprocess.run(cmd, check=True)
    folders = [f"{ASSETS}/{g}/{n}" for g, names in NEEDED.items() for n in names]
    subprocess.run(["git", "-C", str(clone), "sparse-checkout", "set", *folders], check=True)
    if LIBERO_ASSETS.is_symlink() or LIBERO_ASSETS.exists():
        print(f"{LIBERO_ASSETS} exists, leaving it as is")
    else:
        LIBERO_ASSETS.symlink_to((clone / ASSETS).resolve(), target_is_directory=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["fetch", "check"])
    a = ap.parse_args()
    if a.action == "fetch":
        if not shutil.which("git"):
            sys.exit("git is needed to fetch the assets")
        fetch()
    gaps = missing()
    print("assets ok" if not gaps else "missing: " + ", ".join(gaps))
    sys.exit(1 if gaps else 0)


if __name__ == "__main__":
    main()
