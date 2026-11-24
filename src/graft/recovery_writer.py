"""Claude writes a recovery program for a situation the cell's own recoveries could not handle.

Input: the camera twin's estimate (as look() returns it), what was tried and how it failed, the
latest head-camera image, and, on a retry, the previous program with its rehearsal result.
Output: one Python program for tools/g1/recovery_api.py. Nothing here moves the robot: the
behavior tree rehearses the program in the twin first and only runs it on the robot if the
rehearsal succeeds (tools/g1/bt_spec.py, GeneratedRecoveryLeaf).

Every request is cached by content (a rerun with the same inputs is free) and logged with its
tokens and cost to data/g1_studio/claude/ledger.jsonl. A hard budget over the whole ledger
(G1_CLAUDE_MAX_USD, G1_CLAUDE_MAX_TOKENS) refuses new requests once spent. The key comes from
ANTHROPIC_API_KEY (or another credential the SDK finds); it is never logged.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path

from tools.g1.recovery_api import API_DOC

MODEL = "claude-opus-5-5"
USD_PER_MTOK = {"input": 4.0, "output": 20.0}  # claude-opus-5-5, first-party API
ROOT = Path("data/g1_studio/claude")
LEDGER = ROOT / "ledger.jsonl"
CACHE = ROOT / "cache"
MAX_USD = float(os.environ.get("G1_CLAUDE_MAX_USD", "5"))
MAX_TOKENS = int(os.environ.get("G1_CLAUDE_MAX_TOKENS", "300000"))

SYSTEM_TEMPLATE = """You write short recovery programs for a Unitree G1 humanoid robot standing at a
table (right arm, Dex3 hand). The cell is a MuJoCo simulation that stands in for a real cell; the
robot only knows what its head camera measured.

Task: the bowl must end upright and resting on the plate, with nothing else on the plate, and the
hand open (released). The robot's own program and its built-in recoveries already failed; you see
why below. Write a program that brings the cell into a state where the task is done.

{api_doc}
{reference}
Rules:
- Program only with the API above (plain Python, `math` available, no imports). Keep it under 80
  lines. Call look() whenever you need a fresh estimate (e.g. after changing the scene).
- Stay inside REACH; move above objects before descending; carry at least 8 cm above the table.
- Place objects you remove from the plate on free table space inside REACH, away from the bowl
  and the plate (at least 8 cm from both centres).
- End with the hand open and the arm at CLEAR_TCP.
- If the situation cannot be fixed with this hand and API (for example the object is out of
  reach or physically stuck), write a program that only calls note() with the reason and does
  nothing else.
Answer with a short plan (at most 5 lines), then exactly one ```python code block."""


REFERENCE = {
    "wall_normal": """Reference: how the main program moves an upright bowl onto an empty plate
(it works, with the cell's grip; b is the bowl's base centre, the bowl stands on the table):
    s = look(); b = s["bowl"]["origin"]; p = s["plate"]["xy"]
    g = grip_pose(b)
    up = lambda q, h=0.10: [q[0], q[1], q[2] + h]
    move(up(g["xyz"]), R=g["R"], steps=20); move(g["xyz"], R=g["R"], steps=8); close_hand(6)
    move(up(g["xyz"]), R=g["R"])
    h = grip_pose([p[0], p[1], b[2] + 0.012])  # the same grip, bowl over the plate centre
    move(up(h["xyz"]), R=h["R"], steps=20); move(h["xyz"], R=h["R"], steps=8); open_hand(5)
    move(up(h["xyz"]), R=h["R"]); move(CLEAR_TCP, steps=20)""",
    "production": """Reference: how the main program moves an upright bowl onto an empty plate
(it works; b is the bowl's base centre). grip_pose() is not calibrated for this cell's grip:
    s = look(); b = s["bowl"]["origin"]; p = s["plate"]["xy"]
    g = [b[0] - BOWL_RIM_R, b[1], b[2] + BOWL_RIM_DZ]     # near side of the rim
    move([g[0], g[1], g[2] + 0.10]); move(g, steps=8); close_hand(6)
    move([g[0], g[1], g[2] + 0.10])
    d = [p[0] - BOWL_RIM_R, p[1], g[2] + 0.012]           # same offset over the plate centre
    move([d[0], d[1], d[2] + 0.10]); move(d, steps=8); open_hand(5)
    move([d[0], d[1], d[2] + 0.10]); move(CLEAR_TCP)""",
}


def system_prompt(grip: str) -> str:
    return SYSTEM_TEMPLATE.format(api_doc=API_DOC, reference=REFERENCE[grip])


SYSTEM = system_prompt("production")


def spent() -> tuple[float, int]:
    """(USD, tokens) over the whole ledger (cache hits cost nothing)."""
    usd, tok = 0.0, 0
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                usd += r.get("usd", 0.0)
                tok += r.get("input_tokens", 0) + r.get("output_tokens", 0)
    return usd, tok


def build_messages(situation: dict, image_png: bytes | None, retry: dict | None) -> list[dict]:
    content: list[dict] = []
    if image_png:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(image_png).decode("ascii"),
                },
            }
        )
    text = "Head-camera image above (what the robot saw at the last look).\n\n"
    text += "Situation (camera estimate, robot base frame):\n" + json.dumps(situation, indent=1)
    if retry:
        text += (
            "\n\nYour previous program was rehearsed in the twin and did not finish the task.\n"
            "Previous program:\n```python\n" + retry["code"] + "\n```\n"
            "Rehearsal result:\n" + json.dumps(retry["result"], indent=1) + "\n"
            "Fix the program."
        )
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def extract_code(text: str) -> str | None:
    m = re.findall(r"```python\s*\n(.*?)```", text, flags=re.S)
    return m[-1].strip() if m else None


def write(
    situation: dict, image_png: bytes | None = None, retry: dict | None = None, run_dir=None
) -> dict:
    """One Claude request (or a cache hit). Returns {code, plan, text, usage, usd, cached,
    request_id, error}. Refuses (error) when the budget is spent."""
    from tools.g1 import sim as S

    system = system_prompt(S.GRIP)
    messages = build_messages(situation, image_png, retry)
    # cache key: the text inputs plus whether an image was attached, not the image bytes (GPU
    # renders differ in a few pixels between identical runs, which defeated the cache)
    body = {
        "model": MODEL,
        "system": system,
        "situation": situation,
        "retry": retry,
        "image": image_png is not None,
    }
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
    CACHE.mkdir(parents=True, exist_ok=True)
    hit = CACHE / f"{key}.json"
    if hit.exists():
        out = json.loads(hit.read_text(encoding="utf-8"))
        return {**out, "cached": True, "usd": 0.0, "key": key}
    usd, tok = spent()
    if usd >= MAX_USD or tok >= MAX_TOKENS:
        return {
            "error": f"budget spent: ${usd:.2f} of ${MAX_USD:.2f}, {tok} of {MAX_TOKENS} tokens",
            "code": None,
            "cached": False,
            "usd": 0.0,
            "key": key,
        }
    import anthropic

    client = anthropic.Anthropic()
    t0 = time.time()
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=system,
            messages=messages,
            output_config={"effort": "high"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.RateLimitError as exc:
        return {"error": f"rate limited: {exc.message}", "code": None, "cached": False, "usd": 0.0}
    except anthropic.APIStatusError as exc:
        return {
            "error": f"API error {exc.status_code}: {exc.message}",
            "code": None,
            "cached": False,
            "usd": 0.0,
        }
    except anthropic.APIConnectionError:
        return {"error": "network error", "code": None, "cached": False, "usd": 0.0}
    text = "".join(b.text for b in resp.content if b.type == "text")
    u = resp.usage
    cost = (u.input_tokens * USD_PER_MTOK["input"] + u.output_tokens * USD_PER_MTOK["output"]) / 1e6
    out = {
        "model": resp.model,
        "stop_reason": resp.stop_reason,
        "text": text,
        "code": extract_code(text) if resp.stop_reason != "refusal" else None,
        "plan": text.split("```")[0].strip()[:1200],
        "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens},
        "request_id": resp._request_id,
        "seconds": round(time.time() - t0, 1),
    }
    if resp.stop_reason == "refusal":
        out["error"] = "refused"
    elif out["code"] is None:
        out["error"] = "no python code block in the answer"
    hit.write_text(json.dumps(out, indent=1), encoding="utf-8")
    ROOT.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "key": key,
                    "model": resp.model,
                    "input_tokens": u.input_tokens,
                    "output_tokens": u.output_tokens,
                    "usd": round(cost, 4),
                    "run": str(run_dir) if run_dir else None,
                    "request_id": resp._request_id,
                }
            )
            + "\n"
        )
    return {**out, "cached": False, "usd": round(cost, 4), "key": key}
