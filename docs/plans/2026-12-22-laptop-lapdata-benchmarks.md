# Laptop-ready APEX with open lap data and a public-model benchmark

> Executed with one subagent per task; the controller reviews, verifies and
> commits. Steps are tracked at the end of this file.

**Goal:** APEX installs and runs on a laptop with one command, has real lap
data without any account, covers the whole 2026 season, and is compared
fairly with the kinds of F1 model that are publicly available.

**What was found (22 December 2026)**

- FastF1 3.10 lap timing: `livetiming.formula1.com` answers 401 without an F1
  account. FastF1 also tries `livetiming-mirror.fastf1.dev`; this is untested
  (blocked where the plan was written), so code must work whether or not it answers.
- OpenF1 (`api.openf1.org`) serves laps, stints, weather, race control and pit
  stops with no account for every session from 2023 to the 2026 finale.
- Jolpica has the 2026 Qatar and Abu Dhabi results. The season is complete.

## Global constraints

- Python >= 3.10; Windows, macOS and Linux. No new required dependency.
- Every new behaviour has a test; tests use no network. Full suite passes.
- No leakage: a race's features and forecasts use only what existed before it.
- Published model settings change only under a rule written here beforehand.
- Report results honestly, including failures and intervals containing zero.
- Do not overwrite stored results in `runs/` except where a task says so.
- OpenF1 requests go through `apex.ingestion.openf1.fetch` (cached, rate-limited).
- No model identifiers or credentials in the repository.

## Tasks

### 1. Lap data without an account
Files: new `src/apex/ingestion/openf1_laps.py`, `tests/test_openf1_laps.py`;
change `schemas/contracts.py` (source `openf1_real`), `scripts/build_dataset.py`,
`features/winner_features.py` (`SESSION_RE`), other readers of `fastf1_` ids.
- `session_laps(year, round_number, session_name) -> DataFrame` in the lap contract.
- `load_season(year, sessions=("Race",), max_events=None) -> DataFrame`.
- Session ids `openf1_<year>_<round>_<session name>`, round numbers from Jolpica.
- `build_dataset.py season ... --source auto|fastf1|openf1` and `--sessions all`.
  `auto`: FastF1 when it returns laps, otherwise OpenF1 (2023 on).

### 2. Benchmark against publicly available kinds of model
Files: new `src/apex/models/public_baselines.py`, `scripts/benchmark_models.py`,
`tests/test_public_baselines.py`, results in `runs/model_benchmark/`.
Same races, same walk-forward, paired race-bootstrap intervals, against: pole
sitter, championship leader, last winner, Elo, logistic regression, random
forest, gradient-boosted classifier, LightGBM LambdaRank.

### 3. Laptop setup and one command
Files: new `src/apex/cli.py`, `tests/test_cli.py`, `setup_laptop.ps1`,
`setup_laptop.sh`, `docs/LAPTOP.md`; `pyproject.toml` entry point `apex`.
`apex doctor | dashboard | api | update | forecast | test`.

### 4. Complete 2026 and score the real forecasts (after 1)
Append rounds 20-23 to the feature table from OpenF1 laps, after checking that
OpenF1 features agree with the stored FastF1 ones on shared races. Score the
stored pre-race forecasts for rounds 20-22 against results.

### 5. Practice long-run pace feature (after 1)
Long-run pace: per driver, median over practice stints of at least 5 clean laps
of fuel- and compound-corrected lap time, as % gap to the field's best.
**Rule fixed now:** one feature set, one definition, no tuning. Adopt only if
the paired 95% interval of winner log-loss difference on 2024-2025 is wholly
below zero, then report 2026 once. Otherwise record it as rejected.

### 6. Lap-pace model and lap-level dashboard (after 1)
Train on 2023, validate on 2024, test on 2025 with OpenF1 laps. Make the
strategy API use the measured pace. Lap-level tabs work with OpenF1 laps;
season hub shows the benchmark and the scored forecasts.

### 7. Review, full verification on a clean clone, report and README figures.

## Review focus
- Laptop without network or with a rate-limited API: clear message, no traceback.
- Windows paths, `python` versus `py`, spaces in folder names.
- Lap rows with no driver code, no lap time, or no matching stint.
- Sprint weekends, cancelled meetings and round numbering.
- Partial downloads: rerunning resumes and never leaves a truncated table.

## Status
- [x] 1 Lap data: OpenF1 matches the stored FastF1 best laps exactly (352 driver-races)
- [x] 2 Benchmark: none established as better than APEX; two not separable on log loss
- [x] 3 Laptop setup: run on Linux only; Windows and macOS not yet tried
- [x] 4 2026 complete: standings match the official ones
- [x] 5 Long-run pace: rejected
- [x] 6 Lap-pace model level with the previous-lap baseline; API uses measured pace; dashboard rebuilt
- [x] 7 Checked on a clean clone

## Addition: averaging with the closest rivals (rule fixed 22 December 2026, before scoring)

The benchmark could not separate APEX from logistic regression and random
forest. One test: the plain average (equal weights) of the calibrated win
probabilities of APEX, logistic regression and random forest, on all 137
races. **Adopt only if** the paired 95% interval of the winner log-loss
difference from APEX is wholly below zero. No other weights, members or
pooling rule will be tried. The members were seen individually first, so even
a pass would need confirming on 2027 races.
