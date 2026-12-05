"""Alarm policy: what to do about an alarm, in escalating steps, and the failure record.

Actions, mildest first: log, recover (retry / recovery skill), ask_human (pause and route to an
operator), stop. The point of escalation (RESCUE, arXiv 2610.13516): a stop-and-reset costs a run
that might have succeeded, so only the alarms that justify it should stop the robot.
"""

from __future__ import annotations

import fnmatch
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skillwatch.judge import Verdict
from skillwatch.monitor import Alarm
from skillwatch.trace import Episode

ACTIONS = ("log", "recover", "ask_human", "stop")
RANK = {a: i for i, a in enumerate(ACTIONS)}


@dataclass(frozen=True)
class Rule:
    layer: str  # L0..L3 or *
    check: str  # glob over the check name
    severity: str  # info | warn | stop | *
    action: str


DEFAULT_RULES: tuple[Rule, ...] = (
    Rule("L0", "*", "*", "stop"),
    Rule("*", "*", "stop", "stop"),
    Rule("L1", "call_failed", "*", "log"),  # programs handle failed primitives themselves
    Rule("L1", "unexpected_call", "*", "ask_human"),
    Rule("L1", "retry_budget", "*", "ask_human"),
    Rule("L1", "assert:*", "warn", "recover"),
    Rule("L2", "*", "warn", "ask_human"),
    Rule("V", "*", "warn", "ask_human"),  # object-state postcondition from the monitor cameras
    Rule("*", "*", "info", "log"),
)


@dataclass
class AlarmPolicy:
    rules: tuple[Rule, ...] = DEFAULT_RULES
    max_recover: int = 1  # recoveries per episode before escalating to stop
    # log (not escalate) an L2 envelope alarm on a call that itself returned not-ok: the program
    # handles a refused primitive, so the deviation is expected (the v1+hold variant)
    hold_l2_on_failed_call: bool = False
    # "log" turns every L2 alarm into a triage note (used when V checks the outcome instead)
    l2_action: str | None = None
    _recovered: int = field(default=0, repr=False)

    def reset(self) -> None:
        self._recovered = 0

    def action(self, alarm: Alarm) -> str:
        for r in self.rules:
            if (
                r.layer in ("*", alarm.layer)
                and fnmatch.fnmatch(alarm.check, r.check)
                and r.severity in ("*", alarm.severity)
            ):
                act = r.action
                break
        else:
            act = "log"
        if act == "recover":
            self._recovered += 1
            if self._recovered > self.max_recover:
                act = "stop"
        return act


def decide(alarms: list[Alarm], policy: AlarmPolicy | None = None) -> dict[str, Any]:
    """Replay alarms in time order through the policy: first intervention and strongest action."""
    policy = policy or AlarmPolicy()
    policy.reset()
    steps = []
    first = None
    strongest = "log"
    for a in sorted(alarms, key=lambda a: a.t):
        act = policy.action(a)
        if policy.l2_action and a.layer == "L2" and act != "stop":
            act = policy.l2_action
        if (
            policy.hold_l2_on_failed_call
            and a.layer == "L2"
            and a.check == "envelope"
            and a.detail.get("call_ok") is False
        ):
            act = "log"
        steps.append({"t": round(a.t, 3), "layer": a.layer, "check": a.check, "action": act})
        if act != "log" and first is None:
            first = {"t": round(a.t, 3), "action": act, "alarm": a.to_dict()}
        if RANK[act] > RANK[strongest]:
            strongest = act
        if act == "stop":
            break  # the robot is stopped; later alarms would not happen live
    return {"first_intervention": first, "strongest": strongest, "trail": steps}


def failure_record(
    episode: Episode,
    alarms: list[Alarm],
    decision: dict[str, Any],
    verdict: Verdict | None,
    release: str | None = None,
) -> dict[str, Any]:
    """The deployment failure record a triage step (or ANTS) consumes. No ground-truth label."""
    return {
        "schema": "skillwatch.failure_record/v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "episode": episode.id,
        "path": str(episode.path) if episode.path else None,
        "release": release or episode.program_sha,
        "task": episode.task,
        "seed": episode.seed,
        "decision": decision,
        "alarms": [a.to_dict() for a in alarms],
        "verdict": verdict.to_dict() if verdict else None,
        "calls": [
            {"i": c.index, "tool": c.tool, "ok": c.ok, "failure_code": c.failure_code}
            for c in episode.calls
        ],
    }


def needs_triage(decision: dict[str, Any], verdict: Verdict | None) -> bool:
    return decision["strongest"] in ("ask_human", "stop") or (
        verdict is not None and verdict.success is False
    )


def write_record(record: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{record['episode']}.json"
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path
