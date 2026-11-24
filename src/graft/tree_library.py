"""Behavior tree library with versions: every tree that runs is recorded under its name, each new
structure becomes a new version with a parent, a reason, an author (user, auto) and a diff, and
every run is logged against the version it used. A tree can be loaded back by name and version
(studio, CLI) and run on any scene.

    data/g1_studio/tree_library/<name>/v001.json   {version, parent, spec, hash, reason, ...}
    data/g1_studio/tree_library/<name>/changelog.jsonl   one line per version
    data/g1_studio/tree_library/<name>/runs.jsonl        one line per run (version, scene, verdict)

Standard library only (the studio, the runtime and the tests import it).

    uv run python -m tools.g1.tree_library list
    uv run python -m tools.g1.tree_library history <name>
    uv run python -m tools.g1.tree_library show <name> [--version N]
"""

from __future__ import annotations

import argparse
import copy
import difflib
import fcntl
import hashlib
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

LIB = Path("data/g1_studio/tree_library")


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_.-]+", "_", (name or "tree").lower()).strip("_")
    return s[:60] or "tree"


def clean(spec: dict) -> dict:
    """The spec without runtime node ids (they do not change the tree)."""
    spec = copy.deepcopy(spec)

    def strip(n):
        n.pop("id", None)
        for c in n.get("children") or []:
            strip(c)

    strip(spec)
    return spec


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(clean(spec), sort_keys=True).encode()).hexdigest()[:16]


def outline(spec: dict) -> list[str]:
    """One line per node (indented): what a reader compares between versions."""
    lines = []

    def label(n):
        t = n.get("type")
        if t == "tool":
            ps = ", ".join(f"{k}={v}" for k, v in sorted((n.get("params") or {}).items()))
            return f"{n['tool']}({ps})"
        if t == "skill":
            return f"skill: {n.get('name') or n.get('skill')}"
        if t == "retry":
            return f"retry x{n.get('n')}: {n.get('name', '')}"
        return f"{t}: {n.get('name', '')}"

    def walk(n, d):
        lines.append("  " * d + label(n))
        if n.get("type") == "skill":
            return  # a skill is one block; its contents are versioned with the skill
        for c in n.get("children") or []:
            walk(c, d + 1)

    walk(clean(spec), 0)
    return lines


def diff(old: dict | None, new: dict) -> list[str]:
    if old is None:
        return ["(first version)"]
    return [
        line
        for line in difflib.unified_diff(outline(old), outline(new), lineterm="", n=0)
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]


@contextmanager
def _locked(name: str):
    d = LIB / _slug(name)
    d.mkdir(parents=True, exist_ok=True)
    with (d / ".lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield d
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _versions(d: Path) -> list[dict]:
    out = []
    for p in sorted(d.glob("v[0-9][0-9][0-9].json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def add_version(
    name: str,
    spec: dict,
    reason: str,
    author: str = "user",
    parent: int | None = None,
    source_run: str | None = None,
    extra: dict | None = None,
) -> int:
    """Store `spec` as the next version of `name` (or return the version that already has this
    exact structure)."""
    h = spec_hash(spec)
    with _locked(name) as d:
        vs = _versions(d)
        same = next((v for v in vs if v["hash"] == h), None)
        if same is not None:
            return same["version"]
        if parent is None and vs:
            parent = vs[-1]["version"]
        par = next((v for v in vs if v["version"] == parent), None)
        ver = (vs[-1]["version"] if vs else 0) + 1
        rec = {
            "name": name,
            "version": ver,
            "parent": parent,
            "hash": h,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "author": author,
            "reason": reason,
            "diff": diff(par["spec"] if par else None, spec),
            "source_run": source_run,
            **(extra or {}),
            "spec": clean(spec),
        }
        (d / f"v{ver:03d}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        with (d / "changelog.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in rec.items() if k != "spec"}) + "\n")
        return ver


def ensure(name: str, spec: dict, source_run: str | None = None) -> int:
    """The version of `name` with this structure, created (author user) if it is new."""
    return add_version(name, spec, "tree as run (new structure)", "user", None, source_run)


def add_run(name: str, version: int, row: dict) -> None:
    with _locked(name) as d, (d / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"version": version, **row}) + "\n")


def load(name: str, version: int | None = None) -> dict:
    vs = _versions(LIB / _slug(name))
    if not vs:
        raise KeyError(f"no tree '{name}' in {LIB}")
    if version is None:
        return vs[-1]
    v = next((v for v in vs if v["version"] == int(version)), None)
    if v is None:
        raise KeyError(f"tree '{name}' has no version {version}")
    return v


def runs(name: str) -> list[dict]:
    p = LIB / _slug(name) / "runs.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def listing() -> list[dict]:
    out = []
    for d in sorted(p for p in LIB.glob("*") if p.is_dir()):
        vs = _versions(d)
        if not vs:
            continue
        rs = runs(d.name)
        out.append(
            {
                "name": vs[-1]["name"],
                "versions": [
                    {k: v[k] for k in ("version", "parent", "created", "author", "reason", "diff")}
                    | {
                        "runs": sum(r["version"] == v["version"] for r in rs),
                        "done": sum(
                            r["version"] == v["version"] and bool(r.get("truth")) for r in rs
                        ),
                    }
                    for v in vs
                ],
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="behavior tree library (G1 cell)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    h = sub.add_parser("history")
    h.add_argument("name")
    s = sub.add_parser("show")
    s.add_argument("name")
    s.add_argument("--version", type=int)
    a = ap.parse_args()
    if a.cmd == "list":
        for t in listing():
            last = t["versions"][-1]
            print(f"{t['name']:36s} v{last['version']:<3d} {len(t['versions'])} versions")
    elif a.cmd == "history":
        rs = runs(a.name)
        for v in [x for x in listing() if x["name"] == a.name][0]["versions"]:
            head = f"v{v['version']} (parent v{v['parent']}) {v['created']} {v['author']}"
            print(f"{head}: {v['reason']}")
            for line in v["diff"]:
                print("    " + line)
            for r in [r for r in rs if r["version"] == v["version"]]:
                print(f"    run {r.get('run')}: {r.get('scene')} -> {r.get('status')}")
    elif a.cmd == "show":
        print(json.dumps(load(a.name, a.version), indent=1))


if __name__ == "__main__":
    main()
