# APEX: Formula 1 race forecasting and pit-strategy simulation

APEX predicts Formula 1 races and evaluates pit-stop strategies, and it
measures how well it does: every number below comes from forecasts made using
only races that had already happened (walk-forward), compared against simple
baselines, with bootstrap confidence intervals.

- **Race model:** win, podium and points probabilities for every driver, the
  full finishing order and both championships, before the weekend or after
  qualifying.
- **Strategy simulator:** Monte-Carlo comparison of pit-stop plans with tyre
  wear and race progress measured from official lap times, a per-circuit
  pit loss and a safety-car hazard; checked against the strategies teams
  actually ran.
- **Dashboard and API:** a Streamlit season hub (forecasts, standings, model
  accuracy, tyre wear, strategy check) that runs from the committed results,
  and a FastAPI strategy endpoint.

## Results

**Race winner, 137 races (2021-2026), each predicted from earlier races only**

| | APEX | Baseline |
|---|---:|---:|
| Winner log loss (lower is better) | **1.124** | 1.484 (grid-only model) |
| Winner picked correctly | 62.0% | 56.2% (pole-sitter) |
| Winner in the top three picks | 92.0% | 86.1% (first three on the grid) |

The log-loss gain over a grid-only model is solid (-0.360 per race, 95%
interval -0.544 to -0.194). The accuracy edge over "pick the pole-sitter" is
not statistically established (+5.8 points, 95% interval -2.2 to +13.9); in
2026 the two tie at 15 of 23. In F1 the pole-sitter wins more than half the
time, so the model's value is in calibrated probabilities for everyone, not
in beating pole on the top pick.

**Season by season** (same forecasts; every race is listed on the website)

| Season | Races | Top pick won | Winner in top 3 | Pole-sitter won |
|---|---:|---:|---:|---:|
| 2021 | 22 | 12 (55%) | 20 | 11 |
| 2022 | 22 | 12 (55%) | 18 | 10 |
| 2023 | 22 | 19 (86%) | 22 | 14 |
| 2024 | 24 | 12 (50%) | 20 | 11 |
| 2025 | 24 | 15 (62%) | 24 | 16 |
| 2026 | 23 | 15 (65%) | 22 | 15 |
| **All** | **137** | **85 (62%)** | **126** | **77** |

**Against the kinds of F1 model people publish, same races, same protocol**

| Model | Winner picked | Winner in top 3 | Log loss | APEX's log loss is lower by (95% interval) |
|---|---:|---:|---:|---|
| **APEX** | 62.0% | 92.0% | **1.124** | |
| Random forest | 62.0% | 92.0% | 1.174 | 0.050 (-0.020 to 0.124): not established |
| Logistic regression | 60.6% | 87.6% | 1.176 | 0.052 (-0.015 to 0.120): not established |
| LightGBM LambdaRank | 60.6% | 88.3% | 1.248 | 0.124 (0.048 to 0.204) |
| Gradient boosting | 55.5% | 92.7% | 1.266 | 0.141 (0.047 to 0.239) |
| Driver and team Elo | 37.2% | 77.4% | 1.638 | established |
| Championship leader | 44.5% | 79.6% | 1.725 | established |

No model is established as better than APEX on any of five measures, and APEX
has the lowest log loss. But a calibrated logistic regression or random
forest on APEX's own cleaned data comes close enough that 137 races cannot
separate them. These are our own versions with ordinary settings, not other
people's code. Reproduce with `apex benchmark`; all figures are in
`runs/model_benchmark/`.

![Calibration of win and podium probabilities](docs/figures/calibration.png)

Each point groups forecasts by predicted probability and shows how often
those drivers actually won (or finished on the podium); points on the dashed
line mean the probabilities can be taken at face value.

**Pit strategy: the simulator against what teams really did, 27 dry races 2025-2026 (tuned on 2024 only)**

| | Stop count right | First stop, laps off | Compound at first stop right |
|---|---:|---:|---:|
| Simulator, tuned on 2024 | **68.8%** | **6.3** | 53.6% |
| Simulator, untuned | 65.8% | 7.2 | 45.2% |
| Repeat last year at this circuit | 57.7% | 8.2 | 58.0% |
| Always one stop / always hard | 58.9% | - | 55.1% |

![Pit-stop count and timing against baselines](docs/figures/strategy_validation.png)

Each race is simulated from earlier races only: tyre wear, fuel-and-track
gain and pit-lane time at that circuit, and each compound's pace and wear
measured from earlier races' laps (OpenF1 stints joined to official lap
times); each driver starts on the tyre they really started on, and
Pirelli's stint limits (Qatar) are enforced. Two settings the simulator
cannot know (a scale on tyre wear and a time cost per stop for rejoining in
traffic) were tuned on 2024 and frozen. The one established gain is stop
timing: 1.9 laps closer to the real first stop than repeating last year
(95% interval 0.2 to 3.6). The lead on stop count (+9.8 points over "always
one stop", -8.1 to +28.6) is not established, and on compound choice it
is no better than "always hard". Measuring compound pace (soft is 0.09 s a
lap faster than medium in races, not the 0.7 s assumed before) brought the
first stop 2.4 laps closer to the real one (95% interval 0.9 to 3.9) and
compound choice from 25% to 54% (+28.6 points, -2.0 to +55.6: not
established). These changes were made after earlier versions had been
scored on the test seasons; the report sets out that caveat.

When a safety car or VSC comes out, the simulator (set up from earlier races,
told the neutralisation lasts the median length of earlier ones) does not
predict who pits better than a four-feature logistic regression on set age,
stops made, race left and SC versus VSC: on 609 driver decisions in 41
periods of 2025-2026 (fitted on 2023-2024), its gain alone scores log loss
0.529 against 0.491, and adding it to the regression gives -0.025 (95%
interval -0.065 to +0.019). By the rule fixed before the run, that it is
"better than simple rules" or "adds information" is not established
(`python scripts/safety_car_decisions.py`, `runs/safety_car_decisions/`).

**Over- and underfitting: 13 model variants, each refitted before every race**

![Training against next-race loss per variant](docs/figures/fit_diagnostics.png)

Each variant's loss on the races it was trained on (blue) and on the race it
then predicts (orange). Simpler settings underfit: worse on both, and
measurably worse than the published model on the next race. Larger trees, a
short training window and neural networks overfit: much better on the races
they saw and no better on the next one (measurably worse only for a 32-unit
network, which reaches 0.06 on its training races and 2.06 on the next). No
variant is measurably better than the published settings; the best, the
published blend with a small neural network mixed in at one third, is 0.011
lower with an interval that includes zero, so the network is not used. This
check was run after the settings were fixed, as a test of them. The same
check on the strategy simulator's two tuned settings, holding out one season
at a time, shows they add little once compound pace is measured (+1 to +2
points out of season, -8 when tuned on 2026): that tuning step is fitting
noise, and the report says so.

Details, protocol and limits: [`RACE_MODEL_REPORT.md`](RACE_MODEL_REPORT.md).

## How it works

| Step | What happens |
|---|---|
| Data | Official results, qualifying, lap times and pit stops from the [Jolpica API](https://github.com/jolpica/jolpica-f1); tyre stints from [OpenF1](https://openf1.org); practice and lap times from [FastF1](https://docs.fastf1.dev/) with an F1 account, or from OpenF1 without one (2023 on). |
| Features | Grid, qualifying gap, recent form of driver and team (exponentially weighted, prior races only), reliability, record at the circuit; team names joined across renames. |
| Race model | Plackett-Luce (exploded logit) finish-order model: a linear and a gradient-boosted (LightGBM) version, blended, refitted before every race and weighted towards recent races. |
| Model checks | Regularisation, tree size, training window, down-weighting of old races and a neural-network alternative checked against the published settings by next-race loss in walk-forward, not by fit to past races (`scripts/fit_diagnostics.py`); none is measurably better. |
| Calibration | Fitted on earlier out-of-sample races only: a temperature for the win, and a beta-calibration map (two parameters, shrunk towards no change) for the places behind it. |
| Season | Monte-Carlo of the remaining races and sprints with countback tie-breaks and title status. |
| Strategy | Lap-by-lap Monte Carlo with common random numbers across plans: compound pace and wear measured from earlier races, wear curves per circuit (shrunk towards the all-track median), fuel and track gain, pit loss, safety-car hazard, race-specific stint limits (Qatar); recommendation with confidence and sensitivity checks. |

Rejected ideas are recorded too: track temperature, team race pace and
circuit-layout features were tested the same way and did not improve the
model, so they are not in it.

## Try it

On your own computer (Windows, macOS or Linux; Python 3.10 or newer), in the
project folder. Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_laptop.ps1
.\.venv\Scripts\apex start
```

macOS or Linux:

```bash
bash setup_laptop.sh
.venv/bin/apex start
```

That opens the dashboard at <http://localhost:8501> and the API at
<http://localhost:8000/docs>. [`docs/LAPTOP.md`](docs/LAPTOP.md) has the full
guide: lap data without an account (`apex laps`), after a race weekend
(`apex update`), forecasts (`apex forecast`) and troubleshooting.

Website: a one-page showcase of the results lives in [`website/`](website/README.md) (Astro, published on Cloudflare).

The dashboard's Season hub works on a fresh clone with no downloads. To host
it, point [Streamlit Community Cloud](https://streamlit.io/cloud) at this
repository with `streamlit_dashboard.py` as the main file; it installs
`requirements.txt`.

## Limitations

- The top pick only matches the pole-sitter; the gain is in probabilities.
- No pre-race weather forecasts and no live timing feed. Lap data before
  2023 needs an F1 account; from 2023 it comes from OpenF1 without one.
- The strategy simulator models one car: no traffic, rivals' stops,
  safety-car timing or position-dependent stop cost. It never predicts three
  or more stops, its stop-count lead over simple rules is not established,
  and its compound choice is no better than "always hard". Told that a
  safety car or VSC is out, it does not predict who pits under it better
  than a simple regression on tyre age and race state (not established
  either way).
- Fuel mass is estimated, not measured.
- The aero module (CFD run sheets and a drag/downforce surrogate) is
  experimental: it has no CFD results yet and its lap-time estimate uses a
  generic car.

## Reference

The rest of this file documents each part in detail.

### Install and test

```bash
pip install -e ".[ml,fastf1,app,dashboard,dev]"
```

```bash
pytest
```

CI runs the same tests on every push (`.github/workflows/ci.yml`).

## Race model

A Plackett-Luce finish-order model: 62.0% winner accuracy over 137
walk-forward races against 56.2% for picking the pole-sitter, with calibrated
win probabilities. The accuracy edge is not statistically established; the
gain in probability quality is. Results, protocol and limits are in
`RACE_MODEL_REPORT.md`.

The scripts below read `runs/walk_forward_championship/input_features.parquet`,
a race-level feature table that is committed (2018 to 2026 round 23, the full season), so they
run without downloading anything. `python scripts/append_rounds.py` adds newly
finished races to it from OpenF1 laps and official results, without an
account. `data/manual/` holds official results per race and the sprints of
2021-2026 (`sprint_results_<season>.csv`, from Jolpica).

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
# A race weekend in one command (no account needed); after qualifying it uses
# the real grid and qualifying times; penalties as --grid ANT=6, a pit-lane
# start as --grid LEC=PIT; --track until the schedule is published
python scripts/race_weekend.py --race-id 2027_1 --track "Australian Grand Prix"
```

A race that has a result is refused, so stored forecasts stay as they were
made; `python scripts/score_forecasts.py` scores them. The steps
`race_weekend.py` combines are also available on their own:
`fetch_weekend.py` writes the grid and `predict_race.py --entries` forecasts
with it.

```bash
# Remaining races and both championships, sprints included, once a season is
# under way; --driver/--team print each one's title chances
python scripts/forecast_season.py --season 2027 \
  --remaining "2027_2=Chinese Grand Prix" "2027_3=Japanese Grand Prix" \
  --sprint-rounds 2027_2 --driver VER NOR --team Ferrari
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

### Strategy simulator against real races

```bash
python scripts/validate_strategy.py --seasons 2024 2025 2026
```

Replays every dry race through the simulator, set up from earlier races
only, and compares its plan with each lead-lap finisher's real one (tyre
stints from OpenF1, cached in `data/raw/openf1/`). The wear scale and
per-stop cost are tuned on `--calibration-seasons` (2024) and scored on the
rest. Takes about an hour; `--from-results` re-scores the stored results.
`python scripts/make_figures.py` (needs `pip install -e ".[figures]"`)
redraws the charts in `docs/figures/`.

`python scripts/strategy_choice.py` fits a conditional logit that gives a
probability for one, two and three stops from the simulator's time gaps and
last year's stop counts (`runs/strategy_choice/`). On the test seasons it
has the lowest log loss of the methods tried (0.808 against 0.846 for the
tuned single answer), but the gain is not established and it is not used
for recommendations.

`python scripts/safety_car_decisions.py` checks the pit-or-stay-out call when
a safety car or VSC comes out (2023-2026, fitted on 2023-2024, scored on
2025-2026; `runs/safety_car_decisions/`, a few minutes once the OpenF1 and
Jolpica pages are cached; `--from-rows` re-scores the stored rows).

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

The website's 3D track models (`website/data/track_models.json`) come from
OpenF1, which needs no account: one clean race lap per 2026 circuit, with
APEX's stored pre-race picks and the real podium. Rebuild them with:

```bash
OMP_NUM_THREADS=1 python scripts/build_track_models.py
```

OpenF1 answers are cached under `data/raw/openf1`, so a second run makes no
new requests. A race without usable position data is listed under `skipped`
in the JSON (Monaco 2026, for now) and left off the page.

Sprint results are kept in their own file because a sprint shares its
`race_id` with that weekend's Grand Prix. The rebuild writes
`data/processed/sprint_results.parquet`; the committed
`data/manual/sprint_results_<season>.csv` files hold the 2021-2026 sprints. Pass
one to `forecast_season.py --sprint-results` to count completed sprint points.
`walk_forward_championship.py` reads all of them to decide each season's
champion.

## Lap-pace model

```bash
# 1. Import race laps, one file per season -> data/processed/laps_<year>.parquet
python scripts/build_dataset.py season 2023 2024 2025 --source openf1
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
  are read once after choices are frozen. Default: train 2023, validation
  2024, test 2025 (OpenF1 starts in 2023; 2022 needs FastF1 with an account).
- **Result** (`runs/pace_openf1/metrics.json`): on 2025 race laps the model is
  level with simply repeating the previous lap: mean error 0.439 s against
  0.432 s (difference +0.007, 95% interval -0.018 to +0.043). Its 90%
  intervals cover 92.5% of laps. The trained file is not committed.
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

The **Season hub** works on a fresh clone with no lap data or account: final
standings or title chances, the stored race forecasts and how they scored, the
walk-forward accuracy and calibration, the comparison with public kinds of
model, fuel and tyre wear, the strategy check and the feature tests. It reads
only committed files (`apex.reporting`). Other tabs show each race's
prediction against its result. With laps in `data/processed/` (`apex laps
--sessions all`; `APEX_PROCESSED` names another folder) there are also race
pace driver against driver, tyre stints and session summaries.

```bash
uvicorn apex.api.app:app
```

| Request | What |
|---|---|
| `POST /strategy` | Pit-stop advice; `circuit` picks that track's measured pace and wear, otherwise the all-track median |
| `GET /circuits` | Circuits with measurements |
| `GET /forecast/latest` | The newest stored race forecast |
| `POST /aero/lap-delta` | Lap-time estimate for a drag and downforce change |

Try them at <http://localhost:8000/docs>. Each answer names its source in
`pace_provenance`. `APEX_RUN=runs/<name>` uses a trained lap-pace run instead;
the measured pace is the better choice.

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
| `apex.strategy.validation`, `apex.ingestion.openf1` | Real strategies from OpenF1 tyre stints; the simulator checked against them |
| `apex.strategy.regulations` | Pirelli stint limits per race (Qatar 2025: 25 laps, 2026: 27) |
| `apex.features.compound_pace` | Each compound's race pace and wear from OpenF1 stints and official lap times |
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

## Limits in detail

- **Winner accuracy:** the race model does not reliably beat the pole-sitter
  on the top pick (2025: worse, 2026: equal).
- **Missing data:** no pre-race weather forecasts. Sprint points count only
  when a sprint results file is passed to `forecast_season.py`. Sprint results
  are not used as model features. Practice wetness (`practice_wet_lap_fraction`)
  is 0 on every row of the committed table, so the model cannot use it.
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
- **Strategy and race simulation:** one car, no traffic or rivals' stops, no
  incident-specific retirement hazards, and no live timing feed. Checked
  against real strategies in `runs/strategy_validation/` (see
  `RACE_MODEL_REPORT.md`): its first-stop timing is measurably closer than
  repeating last year, its stop-count lead over simple rules is not
  established, and its compound choice is no better than "always hard".
  Its pit-or-stay-out call under a safety car or VSC is no better than a
  logistic regression on tyre age, stops, race left and SC versus VSC, and
  adds no established information to it (`runs/safety_car_decisions/`).

## Other documents

| File | Content |
|---|---|
| `RACE_MODEL_REPORT.md` | Current race model: design, results, calibration, forecasts |
| `scripts/legacy/README.md` | What the legacy scripts were and what replaced them |
| `WINNER_WALK_FORWARD_2026_MEXICO_REPORT.md` | Earlier classifier's 2026 results (history) |
| `WINNER_MODEL_FEATURE_SPEC.md`, `APEX_RACE_WINNER_CONTEXT.md` | Earlier feature spec and leakage rules |
