# skillwatch

Layered runtime monitor for robot skill programs: it watches a deployed skill, raises alarms early,
decides how to respond (log, recover, ask a person, stop), and writes a failure record for triage.

Built for program-style policies (scripts calling primitives such as `move_to_pose`,
`close_gripper`), where there are no network features to probe. Learns only from **successful**
runs; no failure data is needed to fit it.

## Layers

| Layer | Method | When | Fitted? |
|---|---|---|---|
| **L0 safety** | joint position / speed limits, workspace box, heartbeat, step faults | every robot state | no, fixed limits |
| **L1 program** | failed primitive, call timeout, unexpected call (new branch), program crash, operator assertions (Python expressions, e.g. ANTS constraints' `check_code`) | per call | timeouts and known calls come from L2's fit |
| **L2 envelope** | Mahalanobis distance of per-call features (gripper, end-effector xyz, duration, peak joint speed) from successful runs; threshold by split conformal prediction | end of every call | yes, on successes only |
| **L3 judge** | VLM verdict + explanation from keyframes and the call log (Muse Spark via an OpenAI-compatible API; mock offline) | after the episode | no |

**L0 is a software stand-in, not a certified safety function.** On a real cell, limits belong to
the robot controller and a safety PLC (ISO 10218-1/-2:2025, ISO/TS 15066). **L3 never stops the
robot**: VLM success judgements are not reliable enough for that (FailBench, arXiv 2609.03611).

Calls are keyed relative to the last gripper action (`move_to_pose#2@close_gripper#0`), so a retry
early in the program does not renumber everything after it.

The conformal threshold: each calibration success scores the largest distance over its calls;
the threshold is the ⌈(n+1)(1−α)⌉-th smallest score, so a new successful run raises a false L2
alarm with probability ≤ α (if runs are exchangeable). With too few calibration runs for α, the
threshold is infinite (L2 silent) and the model says so.

## Alarm policy (defaults)

| Alarm | Action |
|---|---|
| any L0, any `stop` severity (call timeout, program crash) | stop |
| L1 failed primitive | log (programs handle these themselves) |
| L1 unexpected call, L2 envelope | ask a person |
| L1 assertion | recover, escalate to stop after `max_recover` |
| info | log |

## Results (development estimate)

Logged run `ANTS/data/skillwatch/eval02/` (ASPIRE / LIBERO, bowl on plate, Franka Panda). Fit and
calibrate on seeds 51, 53, 55; test on seeds 52, 54, 56; α = 0.05. **All seeds are ASPIRE
acceptance seeds, so this is a development estimate, not a held-out result.**

| program | test fail / ok | L0 | L1 | L2 | L0+L1+L2: caught / false alarms | flagged at (median fraction of run) |
|---|---|---|---|---|---|---|
| 6092a216e652 | 9 / 25 | 33% / 0% | 100% / 0% | 89% / 4% | **100% / 4%** | 0.58 |
| 212c9c8ae776 | 10 / 24 | 30% / 0% | 80% / 0% | 40% / 0% | **80% / 0%** | 0.57 |

Per layer: caught / false alarms. L2 flags earliest (median 0.21–0.51 of the run); L1 catches more
but later. On 212c9c8ae776, rare branches in the calibration runs push the L2 threshold up (640),
which limits L2 there.

## Quick start

```bash
uv sync
uv run pytest
uv run skillwatch runs --runs ../data/runs                       # programs and labels per seed
uv run skillwatch evaluate --runs ../data/runs --programs 6092a216e652 --out ../data/skillwatch/eval
uv run skillwatch fit --runs ../data/runs --program 6092a216e652 --seeds 51,53,55 --out model.json
uv run skillwatch monitor <run_dir> --model model.json --records-out records/
uv run skillwatch monitor <run_dir> --model model.json --judge muse-spark --dotenv ../.env --token-budget 20000
```

Input today: ASPIRE `cap_harness` run folders (`skillwatch/adapters/aspire.py`). Another backend
needs one adapter that produces `skillwatch.trace.Episode`. Live use: call `Monitor.step()`,
`call_start()`, `call_end()`, `end()` as events arrive; `replay()` does the same for a log.

## Layout

```
src/skillwatch/
  trace.py       Episode, Step, Call, call keys (labels kept apart; monitors never read them)
  monitor.py     streaming Monitor, Alarm, Layer base
  safety.py      L0     program.py  L1 + assertions     envelope.py  L2 + NominalModel
  judge.py       L3 (MockJudge, MuseJudge with disk cache, token budget, fallback)
  policy.py      alarm policy, failure record
  evaluate.py    fit on dev seeds, metrics on test seeds
  adapters/aspire.py
```

## Background

Code-as-Monitor (CVPR 2025) for checks written as code; FAIL-Detect (RSS 2025), FIPER (NeurIPS
2025), RC-NF (CVPR 2026) for success-only detectors with conformal thresholds; Sentinel (CoRL
2024) for combining fast statistical and slow VLM checks; RESCUE (arXiv 2610.13516) on the cost of
false alarms.

## Limits

- Envelopes are per released program: a new program version needs a new fit.
- Only the ASPIRE adapter exists; no real-robot adapter yet.
- No held-out evaluation yet; the L3 judge has not been evaluated on real runs.
