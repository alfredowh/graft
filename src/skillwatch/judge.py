"""L3: post-episode judge. A vision-language model looks at keyframes and the call log and gives a
verdict with a plain-language explanation, for triage and the failure record.

It never stops the robot: VLM success judgements are not reliable enough for that (FailBench,
arXiv 2609.03611: best of 13 detectors at 0.77 balanced accuracy, biased toward "success" on
ambiguous evidence). Model access goes through an adapter; `MockJudge` keeps everything offline.
`MuseJudge` speaks the OpenAI-compatible chat API (Meta's Muse Spark by default), caches every
reply on disk and stops at a hard budget of new tokens.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from skillwatch.monitor import Alarm
from skillwatch.trace import Episode


@dataclass(frozen=True)
class Verdict:
    success: bool | None  # None = cannot tell
    confidence: float
    explanation: str
    source: str  # mock | model:<name> | fallback
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "source": self.source,
            "usage": self.usage,
        }


class Judge(Protocol):
    def judge(self, episode: Episode, alarms: list[Alarm]) -> Verdict: ...


def _summary(episode: Episode, alarms: list[Alarm]) -> str:
    calls = [f"{c.index}:{c.tool}{'' if c.ok else '(FAILED)'}" for c in episode.calls]
    lines = [
        f"Task: {episode.task or 'unknown'}",
        f"Primitive calls in order: {', '.join(calls) or 'none'}",
        "Online monitor alarms: "
        + ("; ".join(f"[{a.layer}] {a.message}" for a in alarms) or "none"),
    ]
    return "\n".join(lines)


class MockJudge:
    """Deterministic offline judge: no verdict, only a summary of what the online layers saw."""

    def judge(self, episode: Episode, alarms: list[Alarm]) -> Verdict:
        worst = [a for a in alarms if a.severity != "info"]
        text = "No model judge configured. " + (
            f"First alarm: [{worst[0].layer}] {worst[0].message}" if worst else "No alarms."
        )
        return Verdict(None, 0.0, text, "mock")


def pick_keyframes(paths: list[Path], k: int = 4) -> list[Path]:
    """First frame, frames after gripper actions, and the last frame; at most k."""
    if len(paths) <= k:
        return list(paths)
    chosen = [paths[0]]
    chosen += [p for p in paths if "after-close-gripper" in p.parent.name][:1]
    chosen += [p for p in paths if "after-open-gripper" in p.parent.name][-1:]
    chosen.append(paths[-1])
    out: list[Path] = []
    for p in chosen:
        if p not in out:
            out.append(p)
    return out[:k]


PROMPT = """You check whether a robot arm completed a manipulation task, from camera keyframes
(in time order) and the program's primitive-call log. Judge only from what the images show; say
null if they do not show the outcome. Reply with JSON only:
{"success": true|false|null, "confidence": 0..1, "explanation": "<one or two sentences: what
happened and, if it failed, at which step and why>"}"""


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class MuseJudge:
    model: str = "muse-spark-1.3"
    base_url: str = "https://api.meta.ai/v1"
    api_key_env: str = "META_API_KEY"
    dotenv: Path | None = None
    cache_dir: Path = Path("data/skillwatch/llm_cache")
    ledger: Path = Path("data/skillwatch/llm_ledger.jsonl")
    token_budget: int = 20_000  # new (uncached) tokens for this judge instance
    max_images: int = 4
    timeout_s: float = 120.0
    spent: int = 0

    def _key(self) -> str:
        if self.dotenv and self.dotenv.exists() and self.api_key_env not in os.environ:
            for line in self.dotenv.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(self.api_key_env + "="):
                    os.environ[self.api_key_env] = line.split("=", 1)[1].strip().strip("\"'")
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set")
        return key

    def _body(self, episode: Episode, alarms: list[Alarm]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"type": "text", "text": _summary(episode, alarms)}]
        for p in pick_keyframes(episode.keyframes, self.max_images):
            data = base64.b64encode(p.read_bytes()).decode("ascii")
            parts.append({"type": "text", "text": f"Keyframe: {p.parent.name}"})
            parts.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
            )
        return {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": parts},
            ],
        }

    def _call(self, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        cached = self.cache_dir / f"{digest}.json"
        if cached.exists():
            return json.loads(cached.read_text(encoding="utf-8")), True
        if self.spent >= self.token_budget:
            raise BudgetExceeded(f"judge token budget {self.token_budget} used up")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._key()}", "Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
        usage = data.get("usage") or {}
        tokens = int(usage.get("total_tokens", 0))
        self.spent += tokens
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(data), encoding="utf-8")
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "who": "skillwatch.judge",
                        "model": self.model,
                        "tokens": tokens,
                        "latency_s": round(time.time() - t0, 2),
                    }
                )
                + "\n"
            )
        return data, False

    def judge(self, episode: Episode, alarms: list[Alarm]) -> Verdict:
        try:
            data, hit = self._call(self._body(episode, alarms))
            text = data["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.S)
            parsed = json.loads(m.group(0) if m else text)
            usage = data.get("usage") or {}
            succ = parsed.get("success")
            return Verdict(
                success=succ if isinstance(succ, bool) else None,
                confidence=float(parsed.get("confidence", 0.0)),
                explanation=str(parsed.get("explanation", ""))[:1000],
                source=f"model:{self.model}" + (":cached" if hit else ""),
                usage={"total_tokens": 0 if hit else int(usage.get("total_tokens", 0))},
            )
        except Exception as exc:  # the monitor never crashes on the model
            return Verdict(
                None, 0.0, f"judge unavailable ({type(exc).__name__}: {exc})"[:300], "fallback"
            )


def get_judge(spec: str, **kw: Any) -> Judge:
    if spec in ("", "none", "mock"):
        return MockJudge()
    if spec.startswith("muse"):
        return MuseJudge(model=kw.pop("model", None) or "muse-spark-1.3", **kw)
    raise ValueError(f"unknown judge {spec!r} (mock | muse-spark)")
