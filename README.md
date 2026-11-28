# APEX - F1 race prediction, strategy and aero from FastF1 data

APEX has four parts:

| Part | What it does | State |
|---|---|---|
| Race model | Predicts finishing order, win and podium probabilities, and both championships. | Evaluated on 133 races; see `RACE_MODEL_REPORT.md`. |
| Lap-pace model | Predicts the next lap time in a stint, with 90% intervals. | Works; needs imported lap data. |
| Strategy simulator | Compares pit-stop strategies for one car by Monte Carlo. | Simplified: no traffic, default assumptions. |
| Aero surrogate | Fits drag and downforce from CFD runs and estimates lap-time effect. | Code only; no CFD results in the repo yet. |

All race data comes from [FastF1](https://docs.fastf1.dev/). The repository
ships no lap data; you import it yourself. `tests/fixtures.py` holds fake laps
for unit tests only, and training refuses them.

## Install and test

```bash
pip install -e ".[ml,fastf1,app,dashboard,dev]"
```

```bash
pytest
```

CI runs the same tests on every push (`.github/workflows/ci.yml`).

## Race model

A Plackett-Luce finish-order model: 62.4% winner accuracy over 133
walk-forward races against 56.4% for picking the pole-sitter, with calibrated
win probabilities. The accuracy edge is not statistically established; the
gain in probability quality is. Results, protocol and limits are in
`RACE_MODEL_REPORT.md`.

The scripts below read `runs/walk_forward_championship/input_features.parquet`,
a race-level feature table that is committed (2018 to 2026 round 19), so they
run without downloading anything. Later 2026 races are in `data/manual/`
(`2026_20.csv`, `2026_21.csv`: official results and qualifying times;
`sprint_results_2026.csv`: the 2026 sprints) and are added with
`--extra-results`.

By default the scripts write into `runs/`, over the committed results; pass
`--out` to write somewhere else.

```bash
# Walk-forward evaluation against baselines (2021 onward)
python scripts/evaluate_race_model.py
```

```bash
# Title-race checkpoints before every race
python scripts/walk_forward_championship.py
```

```bash
# A race weekend in one command (no account needed): adds the completed races in
# data/manual/, and after qualifying uses the real grid and qualifying times;
# penalties as --grid ANT=6, a pit-lane start as --grid LEC=PIT
python scripts/race_weekend.py --race-id 2026_22
```

The steps it combines are also available on their own:
`fetch_weekend.py --race-id 2026_22` writes the grid to
`data/manual/2026_22_grid.csv`, and `predict_race.py` (below) forecasts with
it through `--entries`.

```bash
# Forecast a race that has not been run (add --entries data/manual/2026_22_grid.csv after qualifying)
python scripts/predict_race.py --race-id 2026_22 --track "Qatar Grand Prix" \
  --extra-results data/manual/2026_20.csv data/manual/2026_21.csv
```

```bash
# Remaining races and both championships, sprints included;
# --driver/--team print each one's title chances
python scripts/forecast_season.py --season 2026 \
  --extra-results data/manual/2026_20.csv data/manual/2026_21.csv \
  --remaining "2026_22=Qatar Grand Prix" "2026_23=Abu Dhabi Grand Prix" \
  --sprint-results data/manual/sprint_results_2026.csv --sprint-rounds \
  --driver VER NOR --team Ferrari
```

The championship tables give each driver and team a title probability from
the simulation and a `title_status` from points alone: `clinched`,
`contender` (still mathematically possible) or `eliminated`, with
`max_possible_points` if they won everything left. A contender the simulation
never crowns is reported as below one in the number of simulations, not as 0%.
Give `--sprint-rounds` with the remaining sprint rounds, or with none; left
out, the check assumes every remaining round could hold a sprint, so it never
declares a title settled too early.

To test new features against the current model before adding them:

```bash
python scripts/compare_features.py --set temperature
```

It refits both models before every 2021-2025 race and reports the log-loss
difference with a bootstrap interval. The temperature features, the
race-pace features (`--set race_pace`, each team's race pace and tyre wear in
earlier races) and the layout features (`--set layout`) gave no measurable
gain, so they are not in the model.

### Fuel, track and tyre wear from race laps

```bash
python scripts/race_pace_study.py --seasons 2024 2025 2026
```

Measures, from official lap times and pit stops (no account), how much faster
laps get per lap run (fuel burn plus track grip) and how much time a tyre
loses with age, per race, per circuit (dry races only) and per team. The
first run downloads about 14 pages per race at the API's rate limit (2024-2026
takes about three hours) into `data/raw/jolpica/`; later runs read the cache.
Results for 2021-2026 are in `runs/race_pace/` and `RACE_MODEL_REPORT.md`.
`ParametricPace.for_circuit("runs/race_pace/circuits.csv", "bahrain")` gives
the strategy simulator that circuit's measured numbers.
`python scripts/benchmark_race_pace.py` checks them on later races: a
circuit's history predicts its fuel-and-track gain better than an all-track
median, but not its tyre wear, so circuit wear is pulled towards the
all-track median (by less for circuits with more races).

```bash
python scripts/track_layout_study.py
```

Measures each circuit's layout from its centreline (`data/reference/`, MIT)
and tests whether it predicts wear, fuel gain, pit stops, safety cars or
overtaking at circuits it has not seen. Only the fuel-and-track gain follows
layout, through lap length; `ParametricPace.for_lap_length(km)` uses it for a
new circuit.

`predict_race.py` and `forecast_season.py` accept `--extra-results` for
official results of races missing from the feature table
(`race_id, track, driver, team, grid_position, finish_position, status`).

### Rebuilding the data

This needs network access to the FastF1 data servers. Lap timing also needs an
F1TV account: set `F1_USERNAME` and `F1_PASSWORD` in your shell before
running it (never commit them). Official results need no account.

```bash
python scripts/rebuild_data.py
```

It runs five steps in order and stops at the first one that fails:

| Step | Output |
|---|---|
| `download` | FastF1 sessions in `.fastf1-cache/` (resumable; sessions not yet held are skipped) |
| `laps` | `data/processed/laps_<year>.parquet` |
| `results` | `data/processed/race_results.parquet` |
| `sprints` | `data/processed/sprint_results.parquet` |
| `features` | `runs/walk_forward_championship/input_features.parquet` |

Run it again after a race weekend to add the new round. `--from-step results`
skips the download, `--dry-run` prints the commands, and `--first-year` and
`--last-year` set the range (default 2018 to the current year).

Without an F1TV account, new races can still be added from official results
alone; they then feed prior-race form but carry no practice or qualifying
pace:

```bash
python scripts/build_race_results.py 2026 --out data/processed/race_results_2026.parquet
python scripts/export_extra_results.py --results data/processed/race_results_2026.parquet
```

This writes `data/manual/<race_id>.csv` for each race newer than the feature
table, ready for `--extra-results`.

Sprint results are kept in their own file because a sprint shares its
`race_id` with that weekend's Grand Prix. The rebuild writes
`data/processed/sprint_results.parquet`; the committed
`data/manual/sprint_results_2026.csv` holds the 2026 sprints. Pass either to
`forecast_season.py --sprint-results` to count completed sprint points.

## Lap-pace model

```bash
# 1. Import race laps, one file per season -> data/processed/laps_<year>.parquet
python scripts/build_dataset.py season 2022 2023 2024 2025
```

```bash
# 2. Train, calibrate and report (years from configs/split.json or flags)
python scripts/train.py --run-name pace_v1
```

```bash
# 3. Score laps with a saved run
python scripts/predict.py --run runs/pace_v1 --years 2025 \
  --out data/predictions/pace_v1/scored_2025.parquet
```

- **Split by season:** train seasons fit the model, validation seasons
  calibrate the intervals and are where models are compared, and test seasons
  are read once after choices are frozen. Default: train 2022-23, validation
  2024, test 2025.
- **2026 is a new regulation era:** scoring it sets
  `season_seen_in_training=False`; treat those results as out-of-domain.
- **One step ahead:** each lap is predicted from earlier clean laps in its
  stint. Baselines are the previous lap and a rolling mean.

Try `python scripts/build_dataset.py season 2024 --max-events 3` first; the
first import is slow. `build_dataset.py cache <years> --sessions all
--telemetry` fills the FastF1 cache with every session (telemetry is large and
not yet used by any model).

## Dashboard and API

```bash
streamlit run streamlit_dashboard.py
```

The **Season hub** works on a fresh clone with no lap data or account: the
latest race forecast (before or after qualifying), both championships with
title probabilities and `title_status`, the model's walk-forward accuracy
against the pole-sitter and grid-only baselines with calibration, fuel and
tyre wear per circuit and team, and the feature tests. It reads only the
committed files in `runs/` (`apex.reporting`). With processed laps in
`data/processed/`, the telemetry and on-demand prediction tabs appear beside
it.

```bash
APEX_RUN=runs/pace_v1 uvicorn apex.api.app:app
```

The optional strategy API uses the pace model fitted by that run.

## Where things are

| Path | What |
|---|---|
| `src/apex/` | The library (modules below) |
| `scripts/` | Command-line entry points for the current pipeline |
| `scripts/legacy/` | Scripts for the earlier winner classifier; see its README |
| `data/reference/` | Circuit centrelines (bacinger/f1-circuits, MIT licence) |
| `configs/split.json` | Train, validation and test seasons for the lap-pace model |
| `data/processed/` | Imported laps and race results (not committed) |
| `runs/<name>/` | Stored models, metrics, predictions and forecasts |
| `.fastf1-cache/` | FastF1 download cache (not committed) |

| Module | Responsibility |
|---|---|
| `apex.ingestion.fastf1_loader` | FastF1 sessions to the lap contract in `apex.schemas.contracts` |
| `apex.ingestion.race_results` | Race and sprint classifications; which rounds have been run |
| `apex.features.form_features` | Race-relative weekend features and prior-race form |
| `apex.features.winner_features` | Per-race rows from laps: practice and qualifying pace, results join |
| `apex.models.plackett_luce` | Exploded-logit loss, linear and boosted models, temperature fit |
| `apex.models.race_order` | Blended race model, walk-forward loop, metrics |
| `apex.models.forecast` | Unrun-race forecasts and season outlook |
| `apex.models.championship` | Title simulation with countback and sprint rounds |
| `apex.models.points` | Grand Prix, sprint, shortened-race and disqualification scoring |
| `apex.models.pace`, `apex.features.lap_features` | Lap-pace GBM, conformal intervals, lap features |
| `apex.features.fuel` | Fuel correction and fuel-burn sampling |
| `apex.features.tyre_degradation`, `apex.models.degradation` | Degradation by compound and by stint |
| `apex.features.race_pace`, `apex.ingestion.jolpica` | Fuel/track and tyre wear per race, circuit and team from official lap times |
| `apex.features.track_layout` | Circuit layout measures from track centrelines |
| `apex.strategy` | Parametric pace model and pit-strategy simulator |
| `apex.models.race_monte_carlo`, `apex.models.safety_hazard` | Lap-level race simulation and safety-car hazard |
| `apex.models.replay` | Leakage-safe lap-by-lap replay of a finished race |
| `apex.ingestion.live_timing` | Live event contract; no feed is connected |
| `apex.aero`, `apex.models.aero_surrogate` | CFD run sheets, result checks, surrogate, lap-time estimate |
| `apex.models.winner` | Earlier winner classifier, kept as a baseline |

## Aero

The CFD pipeline runs OpenFOAM (openfoam.com releases) over the car's
attitude: pitch (`aoa_deg`), ride height and yaw.

```bash
python scripts/cfd_study.py write --base cases/base --out cases/study \
  --geometry car.obj --patches carGroup --aref 1.2 --lref 3.6 --origin 1.8 0 0 \
  --designs 20 --velocity 50 --end-time 1500
```

Designs span pitch -1 to 2 degrees, ride height 0 to 40 mm above the base
geometry, and yaw 0 to 4 degrees (`CAR_ATTITUDE_BOUNDS`). Each design becomes
a copy of a base case you have already run by hand, with
the geometry rotated and raised before meshing, the inlet set to the study's
speed, and a force-coefficient output with downforce counted as positive. Run
every `cases/study/<id>/Allrun.apex`, then:

```bash
python scripts/cfd_study.py collect --cases cases/study --out cases/study/results.csv
```

`collect` averages Cd and Cl over the last iterations, marks a case converged
only when both are steady, and checks the table with `validate_cfd`, which
accepts rows marked `openfoam` (the default), `ansys_fluent` or `star_ccm`,
one solver per table. The geometry must face upstream (flow along +x, z up)
and the base `Allrun` must not copy the geometry in, or it would undo the
attitude.

Tested here: case generation, the geometry transform (checked against the
expected rotation on the motorBike surface), meshing and the solver on
OpenFOAM v1912, and reading residuals and cell counts from its logs. The force
output itself could not be produced with the Ubuntu v1912 package, whose
function objects all fail at start-up; use a current openfoam.com release
(for example v2412 under WSL), and check the first case's
`postProcessing/apexForceCoeffs` before running the rest.

The lap-time estimate uses a generic car on a made-up circuit, so it compares
designs under the same assumptions and is not a prediction for a real car.
Candidates proposed by the surrogate must be re-run in CFD.

## Limits

- **Winner accuracy:** the race model does not reliably beat the pole-sitter
  on the top pick (2025: worse, 2026: equal).
- **Missing data:** no pre-race weather forecasts and no practice pace
  after 2026 round 19: the committed feature table ends there, and rounds 20
  and 21 in `data/manual/` carry results and qualifying times only (practice
  laps need an F1TV account). Sprint points count only when a sprint results
  file is passed to `forecast_season.py`; the stored season forecast in
  `runs/season_forecast_2026/` includes them. Sprint results are not used as
  model features.
- **Circuit history:** each driver's record at a circuit follows the circuit
  (`data/reference/race_circuits.csv`), but the committed
  `prior_track_safety_car_lap_rate` was built per event name upstream and is
  only corrected by a rebuild from lap data.
- **Fuel is estimated:** there is no fuel data, so fuel mass is a linear burn
  from an assumed start load. The per-lap gain measured from race laps
  (`runs/race_pace/`) mixes fuel with track grip and has no tyre compounds.
- **Points:** completed races count their official points (including
  half-points races and fastest-lap points up to 2024); rows without them,
  and every simulated race, are scored from position on 25-18-15-12-10-8-6-4-2-1
  with no fastest-lap bonus. Sprints pay 8 down to 1 (3-2-1 in 2021).
  Shortened races follow the season's rules when a distance share is given:
  half points below 75% before 2022, the fixed tables from 2022.
- **Confounders in lap pace:** driver, team, circuit, weather and traffic;
  read `mae_by_track` and `mae_by_compound` in a run's `metrics.json`.
- **Strategy and race simulation:** no traffic, no full strategy search, no
  incident-specific retirement hazards, and no live timing feed.

## Other documents

| File | Content |
|---|---|
| `RACE_MODEL_REPORT.md` | Current race model: design, results, calibration, forecasts |
| `scripts/legacy/README.md` | What the legacy scripts were and what replaced them |
| `WINNER_WALK_FORWARD_2026_MEXICO_REPORT.md` | Earlier classifier's 2026 results (history) |
| `WINNER_MODEL_FEATURE_SPEC.md`, `APEX_RACE_WINNER_CONTEXT.md` | Earlier feature spec and leakage rules |
