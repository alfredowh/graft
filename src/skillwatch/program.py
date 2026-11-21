"""L1: deterministic checks on the skill program itself.

- `call_failed`: a primitive returned not-ok (warn; programs often handle this themselves).
- `call_timeout`: a call runs longer than `margin x` the slowest successful run plus `slack_s`.
- `unexpected_call`: a call key never seen in successful runs (the program took a new branch).
- `retry_budget`: one call key failed more often than the model's conformal retry threshold
  (v2 models, which key a retry like the call it repeats).
- `program_error`: the program crashed or reported not-ok at the end.
- assertions: invariants written as Python expressions, e.g. ANTS constraints' `check_code` or a
  rule a person typed after a failure. An expression that evaluates false raises its alarm.

Durations and known keys come from a fitted `NominalModel`; without one only call_failed,
program_error and assertions run.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from skillwatch.envelope import SKIP_TOOLS, NominalModel
from skillwatch.monitor import Alarm, Layer, State
from skillwatch.trace import Call, Step

WHEN = ("step", "call_end", "end")
_SAFE_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "len": len,
    "any": any,
    "all": all,
    "round": round,
    "sum": sum,
    "bool": bool,
    "float": float,
    "int": int,
}


@dataclass(frozen=True)
class Assertion:
    """`expr` must stay true. Names in scope: step, call, calls, result, math, and safe builtins.

    `step`: dict with t, ee_pos, ee_quat, gripper, q, qd. `call`: dict with tool, key, ok,
    failure_code, t_start, t_end. `calls`: finished calls as dicts. `result`: program result
    (only at `end`). Not a sandbox: assertions are written by the operator or the repair loop.
    """

    name: str
    expr: str
    when: str = "call_end"  # step | call_end | end
    tool: str | None = None  # only for calls of this tool (call_end)
    severity: str = "warn"
    message: str = ""

    def __post_init__(self) -> None:
        if self.when not in WHEN:
            raise ValueError(f"when must be one of {WHEN}")
        compile(self.expr, f"<assertion {self.name}>", "eval")

    @classmethod
    def from_ants_constraint(cls, d: dict[str, Any], when: str = "call_end") -> Assertion | None:
        """An ANTS `Constraint` dict becomes an assertion if its check_code is one expression."""
        code = d.get("check_code")
        if not code:
            return None
        try:
            compile(code, "<check_code>", "eval")
        except SyntaxError:
            return None
        return cls(
            name=d.get("signature") or d.get("id") or "constraint",
            expr=code,
            when=when,
            message=d.get("text", ""),
        )


def load_assertions(path: Path) -> list[Assertion]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("assertions", data) if isinstance(data, dict) else data
    out = []
    for d in items:
        a = Assertion.from_ants_constraint(d) if "check_code" in d else Assertion(**d)
        if a is not None:
            out.append(a)
    return out


def _step_dict(s: Step | None) -> dict[str, Any]:
    return asdict(s) if s is not None else {}


def _call_dict(c: Call, key: str | None = None) -> dict[str, Any]:
    d = asdict(c)
    d["key"] = key
    return d


class ProgramLayer(Layer):
    name = "L1"

    def __init__(
        self,
        nominal: NominalModel | None = None,
        assertions: list[Assertion] | None = None,
        timeout_margin: float = 1.5,
        timeout_slack_s: float = 2.0,
        flag_unexpected: bool = True,
    ):
        self.nominal = nominal
        self.assertions = assertions or []
        self.margin = timeout_margin
        self.slack = timeout_slack_s
        self.flag_unexpected = flag_unexpected
        self._timed_out: set[str] = set()
        self._fired: set[str] = set()
        self._call_dicts: list[dict[str, Any]] = []
        self._fails: dict[str, int] = {}

    def reset(self, state: State) -> None:
        self._timed_out, self._fired, self._call_dicts = set(), set(), []
        self._fails: dict[str, int] = {}

    def _limit(self, key: str) -> float:
        if self.nominal is None or key not in self.nominal.durations:
            return math.inf
        d = self.nominal.durations[key]
        if d.get("n", 0) < 3:  # too few observations to call anything a timeout
            return math.inf
        return self.margin * d["max"] + self.slack

    def _check(self, a: Assertion, t: float, scope: dict[str, Any], key: str | None) -> list[Alarm]:
        if a.name in self._fired:
            return []
        env = {"math": math, **scope}
        try:
            ok = bool(eval(a.expr, {"__builtins__": _SAFE_BUILTINS}, env))  # noqa: S307
        except Exception as exc:  # an assertion bug must not crash the monitor
            self._fired.add(a.name)
            return [Alarm(self.name, "assertion_error", "info", t, f"{a.name}: {exc!r}", key=key)]
        if ok:
            return []
        self._fired.add(a.name)
        msg = a.message or f"assertion failed: {a.expr}"
        return [Alarm(self.name, f"assert:{a.name}", a.severity, t, msg, key=key)]

    def on_step(self, step: Step, state: State) -> list[Alarm]:
        out: list[Alarm] = []
        call, key = state.active, state.active_key
        if call is not None and key is not None and key not in self._timed_out:
            limit = self._limit(key)
            if call.t_start is not None and step.t - call.t_start > limit:
                self._timed_out.add(key)
                out.append(
                    Alarm(
                        self.name,
                        "call_timeout",
                        "stop",
                        step.t,
                        f"{key} running {step.t - call.t_start:.1f} s > limit {limit:.1f} s",
                        key=key,
                        detail={"limit_s": limit},
                    )
                )
        for a in self.assertions:
            if a.when == "step":
                out += self._check(
                    a,
                    step.t,
                    {
                        "step": _step_dict(step),
                        "call": None,
                        "calls": self._call_dicts,
                        "result": {},
                    },
                    key,
                )
        return out

    def on_call_end(self, call: Call, key: str, state: State) -> list[Alarm]:
        out: list[Alarm] = []
        t = state.t
        if not call.ok:
            out.append(
                Alarm(
                    self.name,
                    "call_failed",
                    "warn",
                    t,
                    f"{key} returned not ok ({call.failure_code or call.error or '?'})",
                    key=key,
                    detail={"failure_code": call.failure_code},
                )
            )
            if self.nominal is not None and call.tool not in SKIP_TOOLS:
                n = self._fails[key] = self._fails.get(key, 0) + 1
                limit = self.nominal.retry_threshold
                if n > limit and "retry_budget" not in self._fired:
                    self._fired.add("retry_budget")
                    out.append(
                        Alarm(
                            self.name,
                            "retry_budget",
                            "warn",
                            t,
                            f"{key} failed {n} times; successful runs stay within {limit:.0f}",
                            key=key,
                            detail={"failures": n, "limit": limit},
                        )
                    )
        if (
            self.flag_unexpected
            and self.nominal is not None
            and call.tool not in SKIP_TOOLS
            and key not in self.nominal.durations
            and "unexpected_call" not in self._fired
        ):
            self._fired.add("unexpected_call")
            out.append(
                Alarm(
                    self.name,
                    "unexpected_call",
                    "warn",
                    t,
                    f"{key} never occurred in successful runs",
                    key=key,
                )
            )
        cd = _call_dict(call, key)
        for a in self.assertions:
            if a.when == "call_end" and (a.tool is None or a.tool == call.tool):
                out += self._check(
                    a,
                    t,
                    {
                        "step": _step_dict(state.last_step),
                        "call": cd,
                        "calls": self._call_dicts,
                        "result": {},
                    },
                    key,
                )
        self._call_dicts.append(cd)
        return out

    def on_end(self, state: State) -> list[Alarm]:
        out: list[Alarm] = []
        r = state.result
        if r.get("_ok") is False or r.get("_error"):
            out.append(
                Alarm(
                    self.name,
                    "program_error",
                    "stop",
                    state.t,
                    f"program did not finish cleanly: {str(r.get('_error'))[:200]}",
                )
            )
        result = {k: v for k, v in r.items() if not k.startswith("_")}
        for a in self.assertions:
            if a.when == "end":
                out += self._check(
                    a,
                    state.t,
                    {
                        "step": _step_dict(state.last_step),
                        "call": None,
                        "calls": self._call_dicts,
                        "result": result,
                    },
                    None,
                )
        return out
