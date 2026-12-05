"""Summarize run_case logs: one line per REHEARSAL / ROBOT result."""

import json
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if line.startswith(("REHEARSAL", "ROBOT")):
        k, j = line.split(" ", 1)
        d = json.loads(j)
        keys = (
            "success",
            "bowl_to_plate_xy_m",
            "bowl_tilt_deg",
            "upright",
            "on_plate",
            "camera_bowl_to_plate_m",
        )
        print(k, {x: d.get(x) for x in keys}, d.get("program_error"))
        print(
            "   ",
            [
                n[:110]
                for n in d["notes"]
                if n.startswith(("closed", "after", "slide:", "upright,"))
            ],
        )
    elif line.startswith("OUT") or "run_case" in line:
        print(line[-120:])
