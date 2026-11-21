"""Streaming monitor: layers see robot steps and primitive-call boundaries in time order.

The same code runs live (call `step()`, `call_start()`, `call_end()`, `end()` as events arrive)
and offline (`replay(episode)` turns a logged episode into that event stream). A monitor never sees
`Episode.label`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from skillwatch.trace import Call, Episode, Step, call_keys

SEVERITIES = ("info", "warn", "stop")


@dataclass(frozen=True)
class Alarm:
    layer: str  # L0 safety, L1 program, L2 envelope, L3 judge
    check: str  # e.g. joint_limit, call_timeout, envelope
    severity: str  # info | warn | stop
    t: float  # episode time the alarm was raised
    message: str
    key: str | None = None  # call segment key, when tied to a call
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "check": self.check,
            "severity": self.severity,
            "t": round(self.t, 4),
            "message": self.message,
            "key": self.key,
            "detail": self.detail,
        }


@dataclass
class State:
    """What a layer may read: the stream so far, never the label."""

    t: float = 0.0
    last_step: Step | None = None
    steps_in_call: list[Step] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)  # finished calls
    active: Call | None = None
    active_key: str | None = None
    result: dict[str, Any] = field(default_factory=dict)  # set at end
    task: str | None = None


class Layer:
    name = "L?"

    def reset(self, state: State) -> None:  # noqa: B027
        pass

    def on_step(self, step: Step, state: State) -> list[Alarm]:
        return []

    def on_call_start(self, call: Call, key: str, state: State) -> list[Alarm]:
        return []

    def on_call_end(self, call: Call, key: str, state: State) -> list[Alarm]:
        return []

    def on_vision(self, frame: dict[str, Any], state: State) -> list[Alarm]:
        return []

    def on_end(self, state: State) -> list[Alarm]:
        return []


class Monitor:
    def __init__(self, layers: list[Layer], skip_failed: bool = False):
        self.layers = layers
        self.skip_failed = skip_failed  # key scheme; must match the model's (see key_scheme())
        self.state = State()
        self.alarms: list[Alarm] = []

    def start(self, task: str | None = None) -> None:
        self.state = State(task=task)
        self.alarms = []
        for layer in self.layers:
            layer.reset(self.state)

    def _emit(self, alarms: list[Alarm]) -> list[Alarm]:
        self.alarms.extend(alarms)
        return alarms

    def step(self, step: Step) -> list[Alarm]:
        s = self.state
        s.t, s.last_step = step.t, step
        if s.active is not None:
            s.steps_in_call.append(step)
        out: list[Alarm] = []
        for layer in self.layers:
            out += layer.on_step(step, s)
        return self._emit(out)

    def call_start(self, call: Call, key: str) -> list[Alarm]:
        s = self.state
        s.active, s.active_key, s.steps_in_call = call, key, []
        if call.t_start is not None:
            s.t = max(s.t, call.t_start)
        out: list[Alarm] = []
        for layer in self.layers:
            out += layer.on_call_start(call, key, s)
        return self._emit(out)

    def vision(self, frame: dict[str, Any]) -> list[Alarm]:
        """A processed monitor-camera frame (delivered once perception has finished with it)."""
        s = self.state
        s.t = max(s.t, float(frame.get("t_avail", frame["t"])))
        out: list[Alarm] = []
        for layer in self.layers:
            out += layer.on_vision(frame, s)
        return self._emit(out)

    def call_end(self, call: Call, key: str) -> list[Alarm]:
        s = self.state
        if call.t_end is not None:
            s.t = max(s.t, call.t_end)
        out: list[Alarm] = []
        for layer in self.layers:
            out += layer.on_call_end(call, key, s)
        s.calls.append(call)
        s.active, s.active_key, s.steps_in_call = None, None, []
        return self._emit(out)

    def end(self, result: dict[str, Any] | None = None) -> list[Alarm]:
        self.state.result = dict(result or {})
        out: list[Alarm] = []
        for layer in self.layers:
            out += layer.on_end(self.state)
        return self._emit(out)

    def replay(
        self, episode: Episode, vision_latency_s: float = 1.0, post_watch_s: float = 1.5
    ) -> list[Alarm]:
        """Feed a logged episode through the monitor in time order; returns all alarms.

        A camera frame taken at t reaches the monitor at t + `vision_latency_s` (perception time),
        so vision alarms are never earlier than a live monitor could raise them. The cameras keep
        watching for `post_watch_s` after the program's last step (a release needs time to settle);
        `end()` runs after that."""
        self.start(episode.task)
        events: list[tuple[float, int, int, Any]] = []
        for i, st in enumerate(episode.steps):
            events.append((st.t, 0, i, st))
        last_t = 0.0
        for c, key in zip(episode.calls, call_keys(episode.calls, self.skip_failed)):
            ts = c.t_start if c.t_start is not None else last_t
            te = c.t_end if c.t_end is not None else ts
            last_t = te
            # at equal times: steps first, then call ends, then call starts
            events.append((ts, 3, c.index, ("start", c, key)))
            events.append((te, 2, c.index, ("end", c, key)))
        for i, fr in enumerate(episode.vision):
            ta = float(fr["t"]) + vision_latency_s
            if not episode.steps or ta <= episode.steps[-1].t + post_watch_s:
                events.append((ta, 1, i, ("vision", {**fr, "t_avail": ta}, None)))
        events.sort(key=lambda e: (e[0], e[1], e[2]))
        for _, kind, _, obj in events:
            if kind == 0:
                self.step(obj)
            elif obj[0] == "vision":
                self.vision(obj[1])
            elif obj[0] == "start":
                self.call_start(obj[1], obj[2])
            else:
                self.call_end(obj[1], obj[2])
        self.end(episode.result)
        return list(self.alarms)
