# Safety-car pit decisions and championship scoring, December 2026

Goal: close two gaps the project still documents. (1) The championship
checkpoint scoring picks the champion from Grand Prix points only, without
sprint points or the countback tie-break. (2) The strategy simulator has never
been checked on the decision teams make most often in real time: pit or stay
out when a safety car (SC) or virtual safety car (VSC) comes out.

## Global Constraints

- Branch `claude/gallant-lamport-6ubifz` in /home/user/Apex (now level with
  main at b21d4f2). Commit, do not push.
- Every code fix ships with a test that fails before and passes after.
- `OMP_NUM_THREADS=1 python -m pytest -q` passes before every commit.
- Do not change published model settings or tuned values. If a stored result
  under runs/ changes, regenerate it only with its owning script and state
  before/after; update every figure in README.md / RACE_MODEL_REPORT.md that
  changes.
- Commit messages end with the two attribution lines given in the session's
  commit instructions. No model identifiers in repository files; no
  credentials.
- Raw data caches (data/raw) are not committed and may be empty in a fresh
  container; the ingestion modules refetch from Jolpica and OpenF1 (both
  reachable, no account needed).
- Report suspected defects you could not confirm separately; do not "fix" them.

## Task 1: Championship checkpoints score the real champion

The checkpoint scoring (search for checkpoint_scores; it lives with the
season walk-forward / championship code and scripts/walk_forward_championship.py)
decides the actual champion from Grand Prix points only. Use the full
championship: Grand Prix plus sprint points, and the FIA countback tie-break
(most wins, then most second places, and so on) when points are level.
Confirm with a test built on a constructed season where sprint points or a
countback change the champion. Then check whether any stored season's
champion changes (2021 was decided level on wins-count only if points tie;
check every season the stored results cover) and regenerate stored results
only if a figure changes.

## Task 2: Safety-car pit decisions

Question: when an SC or VSC starts, does the simulator, set up from that
moment with earlier-race data only, predict which drivers pit under it better
than simple rules?

Events: every SC (track status 4) and VSC (6) period in the dry races of
2023-2026 that the strategy validation would accept (no wet tyres, no red
flag stoppage changing tyres), using per-lap track status from the OpenF1
lap contract (src/apex/ingestion/openf1_laps.py, track_status_segments).
Drivers: classified finishers running on the lead lap when the period
starts, on dry tyres, with at least 5 laps left. Outcome: the driver changed
tyres with an in-lap inside the neutralised window (start lap to the lap it
ends), matched as in apex.strategy.validation.actual_plans (Jolpica pit laps
plus OpenF1 stints).

Simulator decision: the driver's real state at the start lap (compound, set
age, stops made, compounds used so far for the two-compound rule, laps left,
stint limit), pace and pit loss set up exactly as scripts/validate_strategy.py
does from races before the target, with the safety car known to be out now
(add simulator support for "neutralised now for k more laps" if it does not
exist: pit loss times sc_pit_loss_factor and the slow laps for the known
remaining duration; k = the period's real remaining length is NOT known to
teams, so use the median SC/VSC length from earlier races). Gain =
best expected time staying out minus best expected time pitting this lap.
Untuned settings only (wear scale 1, no stop cost), no new tuning knobs.

Scoring, with this rule fixed before any result is seen:
- Fit on 2023-2024 events, test on 2025-2026 events.
- Methods: (a) always pit; (b) pit if no stop made yet; (c) pit if set age
  >= k, k fitted on 2023-2024; (d) logistic regression on set age, stops
  made, fraction of race left and SC vs VSC, fitted on 2023-2024 (a simple
  ML baseline); (e) the simulator's decision (pit if gain > 0), and (f) a
  one-feature logistic on the simulator's gain, fitted on 2023-2024;
  (g) logistic on gain plus the features of (d).
- Scores on the test events: log loss, Brier score, accuracy, each with a
  95% interval from resampling races; paired differences against the best
  baseline among (a)-(d).
- Verdict wording: the simulator "adds information" only if (g) beats (d) on
  test log loss with the paired interval entirely below zero; it "is better
  than simple rules" only if (f) beats the best of (a)-(d) the same way.
  Otherwise say it is not established. No other variants may be tried after
  seeing test results; if something must change, report both.
- Store per-event rows and a summary under runs/safety_car_decisions/, a
  script scripts/safety_car_decisions.py that rebuilds them, unit tests for
  the event extraction, outcome matching and the simulator's neutralised-now
  option, and a RACE_MODEL_REPORT.md section plus a README sentence that
  state the result whichever way it goes. Update the README limitation on
  safety-car timing accordingly.
