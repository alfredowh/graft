"""Library of saved recovery programs: a generated program that worked, kept so any behavior tree
can reuse it without asking the writer again (the skill library idea, D2/D18, for the G1 cell).

    data/g1_studio/recoveries/<id>/code.py     the program (tools/g1/recovery_api.py API)
    data/g1_studio/recoveries/<id>/meta.json   where it came from, cost, rehearsal, status

Status: "candidate" (saved automatically after it passed a twin rehearsal and ran on the robot)
or "admitted" (passed the catalog gate: no case worse than the tree without it, at least one
better; `admit` records the gate run). Standard library only (the studio and the tests import it).

    uv run python -m tools.g1.recoveries list
    uv run python -m tools.g1.recoveries show <id>
    uv run python -m tools.g1.recoveries save --run RUN_DIR --file recovery_02.py --name clear_plate
    uv run python -m tools.g1.recoveries admit <id> --gate data/g1_studio/catalog/<run>
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

LIB = Path("data/g1_studio/recoveries")


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return s[:40] or "recovery"


def save(code: str, meta: dict, name: str | None = None) -> str:
    """Store a program; returns its id (the name, made unique)."""
    base = _slug(name or meta.get("name") or "recovery")
    rid, k = base, 2
    while (LIB / rid).exists():
        if (LIB / rid / "code.py").read_text(encoding="utf-8").strip() == code.strip():
            return rid  # the same program is already saved under this name
        rid, k = f"{base}_{k}", k + 1
    d = LIB / rid
    d.mkdir(parents=True)
    (d / "code.py").write_text(code.strip() + "\n", encoding="utf-8")
    meta = {"id": rid, "status": "candidate", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return rid


def load(rid: str) -> tuple[str, dict]:
    d = LIB / _slug(rid)
    if not (d / "code.py").exists():
        raise KeyError(f"no saved recovery '{rid}' in {LIB}")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return (d / "code.py").read_text(encoding="utf-8"), meta


def listing() -> list[dict]:
    out = []
    for m in sorted(LIB.glob("*/meta.json")):
        try:
            out.append(json.loads(m.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return out


def skills() -> list[dict]:
    """One recovery skill per saved program, for the catalog and the studio palette."""
    out = []
    for m in listing():
        out.append(
            {
                "id": f"recover_saved_{m['id']}",
                "name": f"recover · saved: {m['id']}",
                "role": "recovery",
                "enabled": True,
                "saved": m["id"],
                "children": [
                    {"type": "tool", "tool": "look", "params": {"release_first": True}},
                    {
                        "type": "tool",
                        "tool": "saved_recovery",
                        "params": {"recovery": m["id"], "rehearse_first": True},
                    },
                    {"type": "tool", "tool": "look", "params": {}},
                    {"type": "tool", "tool": "on_top_of", "params": {}},
                ],
                "doc": f"Saved program ({m.get('status', 'candidate')}): "
                + (m.get("plan") or "")[:300],
            }
        )
    return out


def admit(rid: str, gate_dir: str, note: str = "") -> dict:
    code, meta = load(rid)
    meta.update(status="admitted", admitted=time.strftime("%Y-%m-%dT%H:%M:%S"), gate=gate_dir)
    if note:
        meta["gate_note"] = note
    (LIB / meta["id"] / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="saved recovery programs (G1 cell)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sh = sub.add_parser("show")
    sh.add_argument("id")
    sv = sub.add_parser("save", help="save a program from a run folder (e.g. recovery_02.py)")
    sv.add_argument("--run", type=Path, required=True)
    sv.add_argument("--file", required=True)
    sv.add_argument("--name", required=True)
    ad = sub.add_parser("admit", help="mark as admitted after a catalog gate run")
    ad.add_argument("id")
    ad.add_argument("--gate", required=True, help="the catalog run folder that shows the gate")
    ad.add_argument("--note", default="")
    a = ap.parse_args()
    if a.cmd == "list":
        for m in listing():
            print(f"{m['id']:28s} {m.get('status', '?'):10s} {m.get('source_run', '')}")
    elif a.cmd == "show":
        code, meta = load(a.id)
        print(json.dumps(meta, indent=1))
        print(code)
    elif a.cmd == "save":
        code = (a.run / a.file).read_text(encoding="utf-8")
        ans = a.run / a.file.replace(".py", ".json")
        extra = (
            json.loads(ans.read_text(encoding="utf-8")).get("answer", {}) if ans.exists() else {}
        )
        rid = save(
            code,
            {
                "source_run": str(a.run),
                "source_file": a.file,
                "model": extra.get("model"),
                "plan": extra.get("plan"),
                "usd": extra.get("usd"),
            },
            a.name,
        )
        print(rid)
    elif a.cmd == "admit":
        print(json.dumps(admit(a.id, a.gate, a.note), indent=1))


if __name__ == "__main__":
    main()
