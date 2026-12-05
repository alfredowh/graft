# skillwatch

Layered runtime monitor for robot skill programs: it watches a deployed skill, raises alarms early,
decides how to respond (log, recover, ask a person, stop), and writes a failure record for triage.

Built for program-style policies (scripts calling primitives such as `move_to_pose`,
`close_gripper`), where there are no network features to probe. Learns only from **successful**
runs; no failure data is needed to fit it.

Part of GRAFT: the package is `src/skillwatch`, and `src/graft/monitor.py` connects it live to the
G1 cell's behavior trees. The results below were logged on ASPIRE / LIBERO and GR1 runs that live
in a sibling ANTS checkout (`ANTS/data/...`); `scripts/skillwatch/export_results.py` rebuilds the
tables from those files.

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

## Results: held-out LIBERO (Franka Panda)

Logged run `ANTS/data/skillwatch/score_libero_heldout/`. Program 6092a216e652, model fitted on
acceptance seeds only (`models/6092a216e652_acc.json`, α = 0.05), scored on **held-out seeds 1–5**
under nominal and six perturbation conditions (pose, pose_far, slip, slip_hard, big, small);
35 runs, 22 failures, 13 successes.

| layers | caught (95% CI) | false alarms (95% CI) | flagged at (median fraction) |
|---|---|---|---|
| L0 | 0/22 (0–15%) | 0/13 (0–23%) | n/a |
| L1 | 18/22 (61–93%) | 1/13 (1–33%) | 1.00 (at the end) |
| L2 | **22/22 (85–100%)** | **9/13 (42–87%)** | 0.80 |
| L0+L1+L2 | 22/22 (85–100%) | 9/13 (42–87%) | 0.80 |

**The held-out false-alarm rate is far above α.** Every L2 false alarm sits on a failed cuRobo
plan (`move_to_pose` refused) that the program retried and recovered from; these refusals are rare
on the acceptance seeds the model was calibrated on, so the conformal guarantee (which assumes
exchangeable runs) does not carry over to new initial states. L2 detects anomalies, not outcomes.
Not tuned on these runs; a fix (e.g. hold an L2 alarm while the program is handling a failed call,
calibrate on more seeds) must be designed and checked on acceptance seeds first.

## Model v2 (under validation)

Three changes aimed at the held-out false alarms, all stored in the model (v1 model files keep v1
behaviour): failed calls are neither scored nor counted in call keys; an L1 `retry_budget` flags a
call that fails more often than calibration allows; an in-call check watches the gripper during
motions. The alpha is split over the three fitted checks, so v2 needs about 3x the calibration runs.
A simpler baseline, `v1+hold` (`--hold-l2-on-failed-call`), keeps the v1 model and only logs an L2
alarm on a call that itself failed. The variant is chosen on new acceptance runs and then scored
once on held-out runs (protocol: `ANTS/data/skillwatch/v2_protocol.md`). Intervals are 95% Wilson.

## Results: GR1 humanoid replay (second robot)

A replay of one hurobo clip (20261016_233859) on GR1 in DexMimicGen (`ANTS/tools/hurobo_to_gr1.py`,
frozen copy sha 562b3a57), **not a released skill**; the `reobserve` variant reads the bowl pose
from simulator state after the grasp (perfect perception). The monitor sees only the reached grip
site and a hand-object touch flag, never object poses. Fit on reobserve seeds 0–29 (α = 0.1, 12
calibration runs), scored with `--configs L1,L2,L1+L2` (no GR1 safety limits configured, so no L0).
Logged in `ANTS/data/skillwatch/score_humanoid_test/` and `score_humanoid_openloop/`.

| test set | fail / ok | L2 caught | L2 false alarms | flagged at (median fraction) |
|---|---|---|---|---|
| reobserve seeds 30–59 (unseen) | 9 / 21 | 9/9 (70–100%) | 5/21 (11–45%) | 1.00 |
| openloop seeds 0–29 (other program version) | 30 / 0 | 30/30 (89–100%) | n/a | 0.87 (3.8 s before the end) |

Open-loop runs score about 180 against a threshold of 13: a program change is obvious to the
envelope. The 24% false-alarm rate is above α = 0.1; 12 calibration runs make the threshold noisy.

With 60 more reobserve seeds (60–119, 49 successes) the model was refitted on seeds 0–29 and
60–119 (35 calibration runs, α = 0.05, v1 envelope; logged in `score_humanoid_test_v2/`): seeds
30–59 caught 8/9 failures (56–98%) with 1/21 false alarms (1–23%), down from 5/21; open-loop still
30/30. A larger calibration set fixed most of the GR1 false alarms at the cost of one missed failure.

## Quick start

```bash
uv sync
uv run pytest tests/skillwatch
uv run skillwatch runs --runs ../ANTS/data/runs                  # programs and labels per seed
uv run skillwatch evaluate --runs ../ANTS/data/runs --programs 6092a216e652 --out data/skillwatch/eval
uv run skillwatch fit --runs ../ANTS/data/runs --program 6092a216e652 --seeds 51,53,55 --out model.json
uv run skillwatch score --runs <runs> --model model.json --seeds 30-59 --out score/   # fixed model, no fitting
uv run skillwatch monitor <run_dir> --model model.json --records-out records/
uv run skillwatch monitor <run_dir> --model model.json --judge muse-spark --dotenv .env --token-budget 20000
```

Input today: ASPIRE `cap_harness` run folders, GR1 replay folders, a native JSON episode
(`skillwatch/adapters/`) and live G1 skills (`graft.monitor`). Another backend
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
  adapters/      aspire, humanoid_replay, native
scripts/skillwatch/  collect_libero.py, run_humanoid_replay.py (data collection, need an ANTS
                     checkout), export_results.py
src/graft/monitor.py the live G1 adapter (fit / score on the G1 cell)
```

## Background

Code-as-Monitor (CVPR 2025) for checks written as code; FAIL-Detect (RSS 2025), FIPER (NeurIPS
2025), RC-NF (CVPR 2026) for success-only detectors with conformal thresholds; Sentinel (CoRL
2024) for combining fast statistical and slow VLM checks; RESCUE (arXiv 2610.13516) on the cost of
false alarms.

## Limits

- Envelopes are per released program: a new program version needs a new fit.
- No real-robot adapter yet; both robots are simulated.
- Held-out false alarms exceed α on both robots (69% LIBERO, 24% GR1): calibration on few seeds
  does not cover new initial states. L2 is flagged per call end, so lead time is limited.
- Small held-out sets (35 LIBERO runs, 30 + 30 GR1 runs); the L3 judge is not evaluated on real runs.
