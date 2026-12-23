# Race model report (finish-order model, November 2026)

> **Update, 22 December 2026: season complete, 137 races.** Rounds 20-23 were
> added with the settings frozen; the 133 earlier predictions are unchanged,
> and the tables below that say 133 races are as first published.
>
> | | 133 races | 137 races |
> |---|---:|---:|
> | Winner accuracy (pole-sitter) | 62.4% (56.4%) | 62.0% (56.2%) |
> | Winner log loss (grid-only) | 1.130 (1.483) | 1.124 (1.484) |
> | Top-three overlap | 68.7% | 68.1% |
>
> - **Rounds 20-23 alone:** 2 of 4 winners picked, as many as the pole-sitter;
>   log loss 0.933 against 1.509 grid-only. Four races establish nothing. Only
>   round 23 is fully blind: the results of rounds 20-22 were known when the
>   November fixes and the December beta map were made.
> - **Forecasts stored before the race** (`runs/forecast_scorecard/`): Las
>   Vegas picked VER at 30.1% (right); Qatar before the weekend VER 41.2%
>   (ANT won, given 14.7%); Qatar after qualifying RUS 37.0% (ANT, 34.8%).
> - **Correction:** the stored São Paulo forecast was called pre-race here. It
>   used only earlier races, but it was first committed eight days after the
>   race, so it is not counted as pre-race.
> - **Final standings** (`runs/season_final_2026/`) match the official ones for
>   all 25 drivers and 11 teams.
> - **Against public kinds of model** (`runs/model_benchmark/`): none is
>   established as better than APEX on any of five measures; logistic
>   regression is not separable from it on any, and random forest only on
>   finishing order. Caveats: our own versions, ordinary settings, APEX's
>   cleaned features, 50 correlated comparisons without correction, and
>   APEX's design was chosen on 2021-2025.
> - **Practice long-run pace** (tested, rejected under a rule fixed beforehand):
>   winner log loss 1.2913 to 1.2901 over 2024-2025, difference -0.001 (-0.031
>   to +0.031); 2026, looked at once afterwards, +0.001 (-0.028 to +0.034).
>   It tracks the finishing order (rank correlation 0.37 in 2024-2025) but
>   less than qualifying does (0.71). `runs/feature_tests/long_run_*.json`,
>   `scripts/long_run_study.py`.
> - **Averaging APEX with those two** (one test, rule fixed beforehand): log
>   loss 1.121 against 1.124, difference -0.003 (-0.037 to +0.029). Not adopted.

This supersedes `WINNER_WALK_FORWARD_2026_MEXICO_REPORT.md`, which describes
the earlier winner classifier and is kept only for history.

## What changed

| Earlier caveat | Status | What was done |
|---|---|---|
| Model only matched "pick the pole-sitter" | Improved, not eliminated | New model is 62.4% vs 56.4% over 133 races. On 2026 alone it still ties pole (13/19 each). See results. |
| Monte Carlo layer produced coarse, tied and zero probabilities | Fixed | Win probability is an exact softmax of fitted strengths. 254 tied/zero rows in the old predictions for 2023-2026, 0 now. |
| Predicted positions among tied drivers depended on row order | Fixed | Strict order; level strengths are separated by grid slot, then recent form. |
| Calibration was unstable (log loss 2.27 calibrated vs 0.86 raw) | Fixed | Continuous temperature fit on earlier out-of-sample races, shrunk towards 1. |
| P2/P3 were ranks, not probabilities | Fixed | Full finishing-position distribution per driver: podium, points, expected position. |
| Podium probabilities too confident for favourites | Improved, not eliminated | Places behind the winner now use a beta-calibration map instead of one temperature: podium log loss 0.2139 to 0.2099 (95% interval of the difference -0.0066 to -0.0020), win unchanged. Drivers given 85-100% still reach the podium less often than predicted (see Calibration). |
| Reliability features were constant | Fixed | The cached `classified` flag is true on every row, retirements included. DNF history is now read from the status text. |
| Team history broke at every rename | Fixed | Toro Rosso/AlphaTauri/RB/Racing Bulls and similar lineages share one history; unlabeled rows are filled from the driver's nearest race. |
| No way to predict a race without its result row | Fixed | `scripts/predict_race.py` forecasts a race that has not been run, before or after qualifying. |
| Future-circuit forecast copied last year's practice and qualifying pace into the target | Fixed | Unrun races use prior-race form only. |
| Championship ties were split equally | Fixed | Countback: most wins, then seconds, and so on. |
| Championship treated classifier scores as log-strengths, making future races nearly uniform | Fixed | Remaining races use calibrated strengths plus a form-drift term for long horizons. |
| No sprint points in forecasts | Fixed | `--sprint-rounds` simulates future sprints; `--sprint-results` adds completed ones. |
| Forecast after qualifying filled missing practice and qualifying times with training medians | Fixed | Inputs the whole field lacks are left out of that forecast; winner log loss 1.134 vs 1.421 in a masked backtest (see Forecasts). |
| Strategy simulator never checked against real races | Done | 54 dry races 2024-2026 against the real strategies; tuned on 2024, tested on 2025-2026 (see Strategy simulator). |
| No check for over- or underfitting | Done | 12 alternatives to the published settings (simpler and more complex, two neural networks and a neural blend), each refitted before every race: none is measurably better out of sample (see Over- and underfitting). |
| Strategy simulator ignored stint limits (Qatar) | Fixed | Pirelli's maximum laps per set are enforced; Qatar 2026 goes from a wrong one-stop to the two stops every team made, and the 2025-2026 stop-count score from 67.6% to 71.4% (with the generic compound figures). |
| Strategy simulator used guessed compound differences (soft 0.7 s/lap faster) | Fixed | Compound pace and wear measured in 76 dry races (soft 0.09 s/lap faster in races); first stop 2.4 laps closer to the real one (0.9 to 3.9) and measurably closer than repeating last year; compound choice 25% to 54%, not established; stop count no measurable change. |
| Strategy simulator never checked on pit-or-stay-out under a safety car or VSC | Done, no gain established | 609 test decisions in 41 periods of 2025-2026 (fitted on 2023-2024): the simulator's call is no better than a logistic regression on tyre age, stops, race left and SC versus VSC, and adds no established information to it (see Pit or stay out under a safety car or VSC). |
| Evaluation on 10 races | Fixed | 133 races (2021-2026), every one predicted from earlier races only, with bootstrap intervals. |

Not fixable from this repository: fuel load is estimated, there is no archive
of pre-race weather forecasts, and no live timing feed. Sprint results are
used for championship points only, not as model features.

## Model

One row per driver per race. The model is a blend of a regularised linear
Plackett-Luce model and gradient-boosted trees trained on the same
exploded-logit loss (winner weight 1, second 0.5, third 0.25). It learns from
the finishing order rather than from one winner label per race.

Features (36, `apex.features.form_features`):

- **Weekend, pre-race:** grid slot, qualifying gap to pole in percent, best-lap
  and practice-pace gaps, relative tyre degradation, team's best qualifying
  gap, grid versus the driver's usual grid, wet-practice fraction, prior
  safety-car rate at the circuit.
- **Form, prior races only:** fast (3-race) and slow (10-race) half-life
  averages of points, finishing position, wins, podiums, grid, qualifying gap,
  places gained and retirements for driver and team; qualifying gap to
  team-mate; season points share; shrunk circuit history.

Absolute lap times are no longer features: they describe the circuit, not the
driver.

## Protocol

- The model design was chosen on 2021-2025 only. 2026 was scored once, after
  the design was frozen. One later change was made after seeing 2021-2026: a
  separate temperature for places behind the winner. It does not affect any
  winner metric below. A second followed in December 2026: that temperature
  was replaced by a beta-calibration map (see Calibration). The map was chosen
  on these same seasons by an earlier experiment, after a first variant had
  failed, and was then adopted under a decision rule fixed before the full
  walk-forward was run. It does not affect any winner metric either.
- On 28 November 2026 a code review found three data bugs, fixed for every
  season alike: circuit history was keyed on the event name (renamed events
  lost their history; Madrid 2026 inherited Barcelona's), a missing
  team-mate qualifying time counted as "level with the team-mate", and one
  2026 row had no team. These are corrections, not choices tuned on 2026,
  but 2026 has now been scored more than once. The fixes moved winner
  accuracy from 61.7% to 62.4% and log loss from 1.135 to 1.130.
- Before every race the model is refitted on all earlier races. Races are
  weighted with a 60-race half-life.
- Temperatures and the beta map are fitted only on earlier out-of-sample
  forecasts.
- Tests assert that changing a race's result changes none of its features.

Reproduce: `python scripts/evaluate_race_model.py`

## Results: 133 races, 2021-2026

| Metric | Model | Pole-sitter / grid-only |
|---|---:|---:|
| Winner accuracy | 62.4% | 56.4% |
| Winner in model's top three | 91.7% | - |
| Mean reciprocal rank of winner | 0.765 | - |
| Top-three overlap | 68.7% | - |
| Race log loss | 1.130 | 1.483 |

Grid-only is a one-feature Plackett-Luce model on grid position, refitted
before each race like the main model.

- Log loss versus grid-only: -0.354 per race, 95% interval -0.529 to -0.183.
  This difference is solid.
- Accuracy versus pole-sitter: +6.0 points, 95% interval -1.5 to +14.3. This
  is **not** statistically established.

| Season | Races | Model accuracy | Pole-sitter | Model log loss | Grid-only log loss |
|---|---:|---:|---:|---:|---:|
| 2021 | 22 | 54.5% | 50.0% | 1.487 | 1.659 |
| 2022 | 22 | 54.5% | 45.5% | 1.232 | 1.805 |
| 2023 | 22 | 86.4% | 63.6% | 0.398 | 1.399 |
| 2024 | 24 | 50.0% | 45.8% | 1.591 | 1.644 |
| 2025 | 24 | 62.5% | 66.7% | 0.992 | 1.122 |
| 2026 | 19 | 68.4% | 68.4% | 1.037 | 1.258 |

The model loses to the pole-sitter in 2025 and ties it in 2026. Its advantage
in those seasons is in the probabilities, not in the top pick.

Against the earlier classifier on the 89 races both predicted (2023-2026):
66.3% vs 60.7% accuracy, log loss 1.016 vs 1.105. The log-loss interval
(-0.240 to +0.049) includes zero.

### Calibration

Win probability:

| Predicted band | Rows | Mean predicted | Observed |
|---|---:|---:|---:|
| 0-2% | 2043 | 0.3% | 0.1% |
| 2-5% | 229 | 3.2% | 2.2% |
| 5-10% | 108 | 7.2% | 5.6% |
| 10-20% | 103 | 13.6% | 16.5% |
| 20-35% | 89 | 27.2% | 25.8% |
| 35-50% | 48 | 42.9% | 52.1% |
| 50-70% | 44 | 60.7% | 56.8% |
| 70-100% | 32 | 83.9% | 90.6% |

Podium probability, before and after the beta map for the places behind the
winner (same 133 races, same strengths, same win probabilities):

| Predicted band | Rows | Mean predicted | Observed | Rows (before) | Mean predicted (before) | Observed (before) |
|---|---:|---:|---:|---:|---:|---:|
| 0-5% | 1689 | 1.3% | 0.6% | 1675 | 1.4% | 0.6% |
| 5-15% | 317 | 9.0% | 7.3% | 341 | 9.1% | 7.6% |
| 15-30% | 214 | 21.4% | 27.1% | 216 | 21.5% | 27.8% |
| 30-50% | 156 | 39.3% | 47.4% | 163 | 39.6% | 49.7% |
| 50-70% | 122 | 59.3% | 62.3% | 105 | 59.5% | 61.9% |
| 70-85% | 99 | 77.9% | 76.8% | 88 | 78.0% | 75.0% |
| 85-100% | 99 | 92.8% | 82.8% | 108 | 94.1% | 84.3% |

Podium probability is still less well calibrated than the win: drivers given
85-100% reached the podium 82.8% of the time (99 rows, 92.8% predicted), and
those given 15-50% did so more often than predicted. The beta map narrows
these gaps only a little; its gain is real but small (below). An explicit
retirement component was tested on 2021-2025 and did not help, so it was not
added.

#### Places behind the winner: beta calibration (adopted December 2026)

The win keeps its own temperature. Places 2 and 3 onward were calibrated with
a second temperature; they now use log-strengths `a * log p + b * log(1 - p)`,
where `p` is the uncalibrated win softmax. This is the diagonal case of
Dirichlet calibration (Kull et al. 2019); `b = 0` is a temperature, and `b`
lets the favourite's later places move differently from the midfield's.
`a` and `b` are fitted on the exploded-logit loss over places 2-3 of earlier
out-of-sample races only (from the 13th such race, as for the temperatures)
and shrunk towards the identity with a penalty worth 10 races.

This variant was chosen on these same seasons: an earlier experiment on
stored predictions tried it after a first variant had failed. To guard
against that search, the rule was fixed before the full walk-forward was run:
adopt only if the paired race-bootstrap 95% interval of the podium log-loss
difference lies entirely below zero and winner log loss and accuracy are
unchanged, with no other variant, prior strength or stage weights tried.
Full walk-forward of the published model, 133 races (2021-2026), identical
except for this step:

| | Temperature | Beta map | Difference (95% interval) |
|---|---:|---:|---:|
| Podium log loss (per driver, mean per race) | 0.2139 | 0.2099 | -0.0040 (-0.0066 to -0.0020) |
| Podium Brier score (mean per race) | 0.0655 | 0.0650 | -0.0005 (-0.0008 to -0.0002) |
| Winner log loss | 1.1298 | 1.1298 | 0 |
| Winner accuracy | 62.4% | 62.4% | 0 |

| Season | Races | Podium log loss, temperature | Beta map | Difference (95% interval) |
|---|---:|---:|---:|---:|
| 2021 | 22 | 0.2322 | 0.2311 | -0.0011 (-0.0030 to +0.0004) |
| 2022 | 22 | 0.2161 | 0.2126 | -0.0036 (-0.0068 to -0.0011) |
| 2023 | 22 | 0.2037 | 0.2032 | -0.0005 (-0.0017 to +0.0007) |
| 2024 | 24 | 0.2437 | 0.2320 | -0.0117 (-0.0240 to -0.0025) |
| 2025 | 24 | 0.1967 | 0.1945 | -0.0022 (-0.0061 to +0.0011) |
| 2026 | 19 | 0.1859 | 0.1814 | -0.0045 (-0.0096 to -0.0007) |

Both conditions hold, so the map is published. Every season moves the same
way; 2024 carries the largest share. The fitted `a` stayed between 0.85 and
1.00 and `b` between 0.30 and 1.13 (latest: a = 0.98, b = 1.13), which
lowers the favourite's chance of second and third more than the midfield's.
The later-place strength `a log p + b log(1 - p)` (p is the raw win
softmax) is highest at p = a / (a + b), 0.46 with the latest fit, so above
that point a higher win probability gives a *lower* strength for places 2-3.
In the 133 races a driver was above that point 58 times (once in each of 58
races), yet the podium order never flipped: the three drivers with the
highest win probability are always the predicted top three in the same
order, and the favourite always has the highest podium probability except
in 2021 round 6, a tie (Verstappen 32.3% win, 75.18% podium; Hamilton 32.2%,
75.22%, inside the simulation noise). This fits the data: a favourite who
does not win has often retired or hit trouble rather than finished second.
Per race in `runs/race_order_walk_forward/later_calibration_comparison.json`
(`python scripts/compare_later_calibration.py`); the temperature version is
kept in `runs/race_order_walk_forward_temperature/`
(`python scripts/evaluate_race_model.py --later-calibration temperature
--out runs/race_order_walk_forward_temperature`).

### Championship checkpoints

`python scripts/walk_forward_championship.py` forecasts the title before every
race of 2023-2026 (93 checkpoints) using only earlier races, and scores every
checkpoint now that all four seasons are finished.
The champion they are scored against counts Grand Prix and sprint points,
with level points split by countback (most wins, then most second places);
it is the official champion in every season (Verstappen 2023-2024, Norris
2025, 423 to Verstappen's 421; Antonelli 2026).
The eventual champion was the favourite at 83% of them, with a mean
probability of 79% (63% with 19+ races left, 91% with six or fewer). By
season: 100% and 97% in 2023, 100% and 98% in 2024, 50% and 46% in 2025,
83% and 77% in 2026 (Antonelli was favourite from round 5 on). Four seasons
is a small sample, and the 2023 and 2024 champions were favourite at every
checkpoint. The title simulation
does not model sprint points: a checkpoint's current points leave out the
sprints already held and no future sprint is simulated, although the
clinched/eliminated bound allows a sprint at every remaining round.
(Before 2026 ended, only 2023-2025 were scored: 70 checkpoints, favourite
at 83%, mean probability 80%.)

## Over- and underfitting

`python scripts/fit_diagnostics.py` (and `--variants neural`) refits the
model before each of the 133 races from 2021 at the published settings and
at simpler and more complex ones, and records two numbers: the winner log
loss on the races it was trained on, and on the race it then predicts. A
model that overfits has a low first number and a worse second one; one that
underfits has both high. Losses are before the calibration step, so the
variants are compared on their raw output; that step would partly repair an
over-confident variant, so the worst next-race numbers below overstate
what a calibrated version would score. Intervals resample races, paired
with the published model.

Two caveats. The published settings were fixed before this check, which
reuses the 2021-2026 races (2026 included), so it tests the settings rather
than choosing them. And the trained-on column is an unweighted mean over
all training races while the models weight recent races more, so the gap
partly reflects how much a variant forgets: a 20-race half-life shows no
gap largely because it barely fits the older races in that average.

| Variant (simpler to more complex) | Trained-on races | Next race | Next race vs published (95% interval) |
|---|---:|---:|---|
| Linear only, l2 30 | 1.244 | 1.184 | +0.041 (+0.011 to +0.073) |
| Blend, 40 tree rounds | 1.196 | 1.185 | +0.043 (+0.019 to +0.065) |
| Linear only, l2 3 | 1.193 | 1.166 | +0.023 (-0.006 to +0.053) |
| Linear only, l2 0.3 | 1.158 | 1.175 | +0.033 (-0.010 to +0.077) |
| **Published blend** (l2 3, 5-leaf trees, 120 rounds, half-life 60 races) | **1.089** | **1.142** | - |
| Published blend + neural network (one third) | 0.994 | 1.131 | -0.011 (-0.038 to +0.016) |
| Trees only | 1.020 | 1.157 | +0.014 (-0.016 to +0.044) |
| Neural network only, 8 hidden units | 0.863 | 1.178 | +0.035 (-0.046 to +0.115) |
| Blend, last 40 races only | 0.831 | 1.157 | +0.015 (-0.030 to +0.061) |
| Blend, 15-leaf trees, 400 rounds | 0.408 | 1.198 | +0.056 (-0.025 to +0.143) |
| Neural network only, 32 hidden units, l2 0.3 | 0.063 | 2.057 | +0.915 (+0.532 to +1.316) |
| Blend, half-life 20 races | 1.144 | 1.144 | +0.002 (-0.025 to +0.030) |
| Blend, old races not down-weighted | 1.075 | 1.167 | +0.024 (+0.007 to +0.042) |

![Training against next-race loss per variant](docs/figures/fit_diagnostics.png)

- **Underfitting:** the strongly regularised linear model and the blend with
  few trees are worse on both columns; they cannot express what the data
  holds. Both are measurably worse than the published model.
- **Overfitting:** larger trees, the neural networks and a short training
  window fit the races they saw far better (down to 0.06) and the next race
  no better; only the 32-unit network is measurably worse on it. That
  network is the textbook case: near-perfect on its training races, 2.06 on
  the next one (partly over-confidence that calibration would reduce).
- **The published settings sit at the bottom of the U:** no other variant
  is measurably better on the next race (the neural blend is 0.011 lower,
  not established), and their gap (0.05) is small. Some gap is expected for
  any fitted model, since it was fitted to those races. Not down-weighting
  old races is measurably worse (+0.024), which supports the half-life.
- **Neural network (tried, not adopted):** a small ranking network (one
  hidden tanh layer plus a linear skip connection, trained on the same
  exploded-logit loss with weight decay, averaged over two random starts;
  `apex.models.plackett_luce.NeuralPlackettLuce`, gradient checked in the
  tests). On its own it overfits; mixed in at one third it is 0.011 better
  on the next race, with an interval that includes zero (-0.038 to +0.016).
  That is the best of 12 alternatives tried, so a gain this small is what
  chance alone would produce, and the network is far slower to fit (about
  9 s per random start, against under a second for the published blend).
  It stays off (`RaceOrderModel(neural_weight=...)` turns it on). About 190
  races of 20 drivers is a small dataset for a network; with lap-level
  inputs (practice long runs, telemetry) it would be worth trying again.

**Strategy tuning, one season held out at a time**
(`runs/fit_diagnostics/strategy_tuning.csv`): the two settings are chosen
on one season (most stop counts right, ties broken by first-stop error, as
in the main run) and scored on the other two. These columns count every
simulated driver in those seasons, not only the 336 with a last-year
baseline in the main table.

| Tuned on | Settings chosen | Accuracy on the tuning season | On the other seasons | Untuned, other seasons |
|---|---|---:|---:|---:|
| 2024 | wear x2.0, 15 s per stop | 64.2% | 62.3% | 60.0% |
| 2025 | wear x2.0, 15 s per stop | 62.2% | 63.4% | 62.1% |
| 2026 | wear x1.4, 15 s per stop | 64.3% | 52.4% | 60.5% |

With measured compound pace the untuned simulator is already at 60-62%,
and the tuning adds little: +2.3 and +1.3 points out of season when tuned
on 2024 or 2025, and tuned on 2026 it is 8.1 points worse than not tuning.
The grid is flat (on 2024 three pairs tie at 64.2%, separated only by
first-stop error) and the chosen values sit at its edge. That is a tuning
step fitting noise, mildly overfit; the main table keeps the protocol
declared in advance (tune on 2024), and its tuned-minus-untuned gain on
stop count is +3.0 points (-0.6 to +9.7), not established. (With the
generic compound figures the same check gave 7 to 10 points: the tuning
was then compensating for wrong compound figures.)

## Temperature features (tested, not adopted)

Four features were tested on 2021-2025 (114 races), with 2026 left untouched:
the practice track temperature (`track_temp_z`), relative tyre degradation
times heat (`degradation_x_heat`), and how each driver and each team has done
against their usual form in hot or cold races before (`driver_heat_effect`,
`team_heat_effect`, prior races only, shrunk towards zero).

| | Current model | With temperature |
|---|---:|---:|
| Winner log loss | 1.145 | 1.145 |
| Winner accuracy | 61.4% | 61.4% |

Log-loss difference -0.0002, 95% interval -0.023 to +0.022. They are
therefore not in the model; 2026 was not scored with them.

What this does and does not show: weekend temperature adds nothing that grid,
qualifying pace and form do not already carry, at the level of who wins. It
does not show that temperature is irrelevant to lap time or tyre wear; that
needs lap data and belongs to the degradation work. The features stay in
`apex.features.form_features.TEMPERATURE_COLUMNS` and the test reproduces
with `python scripts/compare_features.py --set temperature`.

## Fuel, track and tyre wear from race lap times

Measured for 135 races (2021 to 2026 round 22; Belgium 2021 had no racing
laps) from official lap times and pit stops (`scripts/race_pace_study.py`,
Jolpica API, no account). Per race, clean laps are fitted with one pace per
driver, a term for each lap run (fuel burn and the track gaining grip, which
cannot be told apart here) and a tyre-age curve; tyre age resets at each stop
while the lap count keeps rising, which separates the two. Pit, first,
safety-car and traffic laps are dropped. Output: `runs/race_pace/races.csv`,
`circuits.csv` and `teams.csv`.

- **Fuel and track:** laps get 0.057 s faster per lap (median of the 127 dry
  races; 10th-90th percentile 0.036 to 0.084). The strategy model's built-in
  assumption, 0.032 s/kg at 1.6 kg/lap = 0.051 s/lap, is consistent.
- **Tyre wear:** a 20-lap-old tyre is 0.9 s slower than a new one (median),
  highest at Suzuka and Bahrain (2.4 s) and Barcelona (1.7 s), lowest at
  Monaco and Jeddah (0.2 s or less), among circuits raced more than once.
  These are each circuit's median before the shrinkage described below
  (`raw_deg_at_20_laps_s` in `circuits.csv`; shrunk, about 2.1, 1.5, 0.4 and
  0.2 s). The data has no compounds, so this is an average over the tyres
  used.
- **Wet or drying races** are flagged when the field's lap times spread more
  than 6% (dry races: 1.2 to 5.8%) and left out of the circuit table: Imola
  2021, Monaco 2022, Singapore 2022, Canada 2024, Australia 2025, Silverstone
  2025 and Brazil 2026, plus Monaco 2024 (dry; its red-flag restart and slow
  tyre-saving laps spread the times).
- **Wear that looks negative** (14 of 127 dry races, among them Canada and
  Las Vegas 2026) means laps got faster with tyre age beyond the lap-count
  term: graining clearing or the track rubbering in, not wear. The strategy
  model turns such a curve into no wear rather than tyres improving.
- **Qatar** varies too much to rely on: five races range from -1.2 s (2024,
  many stops and safety cars) to +1.5 s (2026), and 2025 had a 25-lap stint limit.

**Out-of-sample check** (`python scripts/benchmark_race_pace.py`, 95 dry
races at circuits measured before, each predicted from earlier races only):

| Prediction from | Progress error (s/lap) | 20-lap tyre loss error (s) |
|---|---:|---:|
| Circuit median, pulled towards all tracks (what `circuit_table` now does) | 0.011 | 0.64 |
| Median of all earlier races | 0.015 | 0.65 |
| Median of earlier races at the same circuit | 0.011 | 0.72 |
| Last race at the same circuit | 0.012 | 0.72 |

The circuit's own history predicts the fuel-and-track gain better (difference
-0.004 s/lap, 95% interval -0.007 to -0.001). On its own it does **not**
predict tyre wear better than one figure for every track (+0.06 s, interval
-0.08 to +0.21): a race's measured wear swings by about 0.7 s from year to
year, about as much as circuits differ, because compounds, temperature and
rules change. So `circuit_table` now pulls each circuit's wear towards the
all-track median, by more for circuits with few races (weight n·τ²/(n·τ²+σ²),
with the between- and within-circuit variances estimated from the races;
about 0.42 for one race, 0.78 for five). That is no worse than the all-track
figure (-0.02 s, interval -0.13 to +0.10) while keeping real differences
such as Bahrain and Suzuka (about 2.1 s) against Jeddah (0.2 s). The
strategy model's default wear was lowered to the measured median (0.9 s at
20 laps for a MEDIUM, from 1.5 s); its benchmark error (0.60 s) is not out
of sample, since the default was set from the same races.

**Track layout.** Layout features (lap length, corners, slow corners,
corners per km, degrees turned per km, share of the lap cornering or on
straights, longest straight) were computed for 33 circuits (30 of them in
the race-pace table) from track centrelines (`apex.features.track_layout`,
MIT-licensed data in `data/reference/`). Each question was tested
leave-one-circuit-out, which is where layout is useful: a circuit with no
history (`python scripts/track_layout_study.py`,
`runs/track_layout/study.json`).

| Does layout predict... | Layout error | Other circuits' median | Verdict |
|---|---:|---:|---|
| Fuel-and-track gain (s/lap) | 0.012 | 0.016 | helps (interval -0.008 to -0.002) |
| Tyre wear at 20 laps (s) | 0.78 | 0.72 | no; not better (interval -0.002 to +0.115) |
| Pit stops per driver (red-flag pit-lane waits excluded) | 0.53 | 0.56 | no measurable gain |
| Safety-car laps per race | 3.5 | 3.0 | no; worse |
| How closely the finish follows the grid | 0.172 | 0.166 | no measurable gain |

The fuel-and-track result is lap length alone (Spearman -0.75 with the
circuit's gain; no other measure adds anything): a longer lap burns more fuel,
so each lap gains more. `ParametricPace.for_lap_length` uses it for a circuit
with no races: 0.0248 - 0.0161 × length_km s/lap. No layout measure, alone or
together, predicted tyre wear; that depends on surface, temperature and
compounds, which centrelines do not carry. In the race model, grid position
times twistiness, grid times the longest straight, and each team's earlier
form at twisty tracks (`LAYOUT_MODEL_COLUMNS`) made 2021-2025 forecasts
slightly worse (log loss +0.008, interval -0.010 to +0.026; accuracy 60.5%
against 61.4%), so they are not in the model (`compare_features.py --set
layout`).

Each team's race pace and tyre wear against the field are also measured
(`team_race_pace`). 2026 so far, mean gap to the median team at a 12-lap-old
tyre: Mercedes -1.6%, Ferrari -1.4%, McLaren -1.2%, Red Bull -1.1%, the
midfield within 0.7%, Aston Martin +1.8% and Cadillac +2.0%. Team wear
differences are small (within 0.01 s/lap for all but Cadillac).

**As race-model features (tested, not adopted).** Each team's race pace and
wear in earlier races (`RACE_PACE_COLUMNS`, exponentially weighted, wet races
skipped) were tested on 2022-2025 (92 races) with 2026 left untouched:

| | Current model | With race pace |
|---|---:|---:|
| Winner log loss | 1.063 | 1.068 |
| Winner accuracy | 63.0% | 60.9% |

Log-loss difference +0.005, 95% interval -0.005 to +0.015: no gain. Grid,
qualifying pace and points form already carry what a team's recent race pace
says about who wins. Reproduce with `python scripts/compare_features.py --set
race_pace --first-season 2022 --last-season 2025`.

## Strategy simulator against real races

`python scripts/validate_strategy.py --seasons 2024 2025 2026` replays every
dry race through the pit-strategy simulator and compares its plan with what
each lead-lap finisher actually did. Tyre compounds come from OpenF1, laps
and pit stops from Jolpica.

Protocol:

- Each race uses earlier races only: the circuit's tyre wear and fuel-and-track
  gain from `runs/race_pace/races.csv` rows before it (shrunk towards the
  all-track median), the median pit-lane time at that circuit before it,
  and each compound's pace and wear from `runs/compound_pace/races.csv`
  rows before it (below).
- Each driver starts on the tyre they really started on; the simulator
  searches one, two and three-stop plans (about 5,600 per start) and picks
  the lowest expected race time.
- The simulator has no notion of track position, so two settings were tuned
  on the 19 dry races of 2024 only: a scale on tyre wear and a time cost per
  stop beyond the pit lane (rejoining in traffic). Three of 20 pairs tie on
  2024 stop counts (64.2%); the tie is broken by first-stop error, which
  picks wear x2.0 and 15 s per stop (x1.4 with 3 or 6 s score 68.2% and
  66.7% on the test, 6.5 and 6.7 laps off, 52.7% and 53.3% compounds: the
  results below do not hinge on the pick).
- 2025 and 2026 are the test: 35 dry races simulated, 432 drivers. Methods
  are compared on the same 336 drivers in the 27 of those races held at a
  circuit raced the year before (the "repeat last year" baseline needs one);
  intervals resample whole races.
- 15 of 69 races were left out: 9 wet or mixed (wet tyres used, or lap times
  spread like a wet race), 5 red-flagged (five or more cars over a minute in
  the pit lane, tyres changed during the stoppage), and Monaco 2024, which
  was dry but red-flagged on lap 1; the free tyre change and slow restart
  spread its lap times enough for the wet check to catch it. Pit-lane passes
  on the same tyres (Canada 2025) and drive-throughs are not stops.
- Pirelli's maximum stint length is enforced where one applied (Qatar: 25
  laps in 2025, 27 in 2026; `apex.strategy.regulations`).
- Candidate plans are the simulator's own (a lap grid for one, two and three
  stops); rivals' real plans are not offered, so the answer cannot be copied
  from the race being scored.
- Caveat on the order of work: three changes were made after earlier runs
  had been scored on 2025-2026: the tuning step, the stint limits (prompted
  by Qatar 2026) and the measured compound figures (prompted by the
  simulator picking softs). None uses a test race's outcome to set a number
  (the compound figures come only from races before each target), but the
  test seasons prompted them. The measured compounds were made the default
  after both versions had been scored on 2025-2026, although the new default
  is slightly worse on the earlier headline (stop count, not significantly);
  the compound-choice metric was added in the same change it improves; and
  the first-stop timing gain is the best of four variants compared on the
  test seasons, with the tuned pair behind it picked by a tie-break. The
  hand-set constants of the compound measurement (40 laps and 3 drivers per
  compound, shrinkage weight n/(n+2), medians, wear as a difference to
  medium) were fixed when the module was written, before any run with it,
  and not changed after. The case for the default rests on prior grounds:
  a measurement from earlier races replaces an unsupported 0.7 s guess, and
  the test results are consistent with it. Read the held-out figures as
  suggestive, not settled.

**Compound pace measured from race laps** (`python scripts/compound_pace_study.py`,
`apex.features.compound_pace`). OpenF1 stints give each lap its compound and
the real age of its set; per race, lap time = driver + progress x lap +
offset[compound] + wear[compound] x age, with MEDIUM as reference. Over 76
dry races (2023-2026), medians:

| | Pace vs MEDIUM | Wear (s per lap of age) | Races | Generic figures used before |
|---|---:|---:|---:|---|
| Soft | -0.09 s (10th-90th percentile -0.47 to +0.24) | 0.057 | 36 | -0.7 s, 0.054 |
| Medium | 0 | 0.056 | 76 | 0, 0.033 |
| Hard | +0.09 s (-0.21 to +0.52) | 0.045 | 70 | +0.5 s, 0.019 |

In races the soft is barely faster than the medium and wears about as fast;
the generic figures made it 0.7 s a lap faster, so the simulator picked it
almost every time. The simulator uses only the soft and hard figures
relative to medium (pace, and wear as a difference); the medium wear level
still comes from each circuit's race-pace curve, which averages over the
compounds used. Laps of a driver whose pit stops in the official timing do
not each match an OpenF1 tyre change within a lap are left out (23 drivers
in 8 races, 14 of them at Miami 2025). Races where the field stopped
together (for example under a safety car) separate progress and wear
poorly; their spread of first-stop laps is in `first_stop_iqr_laps`, and
the medians damp them. Teams choose compounds, so these medians still carry
selection (a soft run only in clean air looks better); the driver terms
remove car pace, not those choices.

| Method (test races) | Stop count right | 95% interval | Races matched | First stop, laps off | Compound at first stop right |
|---|---:|---|---:|---:|---:|
| Simulator, tuned on 2024 | 68.8% | 54.3 to 82.0 | 22 of 27 | 6.3 (5.2 to 7.5) | 53.6% (36.1 to 71.6) |
| Simulator, untuned | 65.8% | 51.0 to 80.1 | 21 of 27 | 7.2 (5.9 to 8.5) | 45.2% (28.2 to 62.2) |
| Repeat last year at this circuit | 57.7% | 43.1 to 72.6 | 17 of 27 | 8.2 (6.2 to 10.6) | 58.0% (43.5 to 71.3) |
| Always one stop / always hard | 58.9% | 42.7 to 74.3 | 18 of 27 | - | 55.1% (38.8 to 70.2) |
| *Before: tuned, generic compounds* | *71.4%* | *59.2 to 82.7* | *23 of 27* | *8.7* | *25.0%* |

"Races matched" compares the most common stop count among each race's
lead-lap finishers. The last row is the same simulator with the generic
compound figures (`runs/strategy_validation_generic_compounds/`).

- **Stop timing is the established gain:** the tuned simulator's first stop
  is 1.9 laps closer to the real one than repeating last year (95% interval
  0.2 to 3.6) and 2.4 laps closer than with the generic compound figures
  (0.9 to 3.9). Untuned it is 1.0 lap closer than last year (-0.4 to +2.6).
- **Stop count:** ahead of the rules of thumb (+9.8 points against "always
  one stop", -8.1 to +28.6; +11.0 against "repeat last year", -6.1 to
  +28.8) but not established; against the generic-compound version -2.7
  (-14.3 to +6.0), no measurable change. It chose two stops for 170 of 432
  test drivers, teams did two or more for 188; it never chose three or
  more, which 33 test drivers made.
- **Compound choice:** measured figures took it from 25% to 54% (+28.6
  points, -2.0 to +55.6, not established). It is not better than "always
  hard" (-1.5 points, -16.5 to +12.1) or last year's most common choice
  (-4.5, -21.7 to +11.9).
- **Stops at the end of lap 1** (planned to meet the two-compound rule,
  which real teams avoid): 2 of 54 races in each version, down from 5 and 6.
- **Qatar 2025:** the 25-lap limit forces two stops, which all 13 drivers
  made and the simulator predicts; the rules of thumb miss it.
- What is still missing: traffic and track position, rivals' stops, the
  timing of safety cars (stops under one are cheap), and three-stop races.

**Qatar 2026 (29 November, not among the validated races: the validation was
run before it was in the race-pace table, and each target sees only earlier
races, so adding it changes none of those results).** All eight lead-lap
finishers stopped twice, six of them under the lap-11 virtual safety car, because of
the 27-lap limit; six ran medium, hard, hard. With the limit and measured
compounds the simulator chose two stops for every driver (right), on laps 19
and 39 against a real lap 11 driven by the virtual safety car. Untuned it chose
medium, hard, hard, the real sequence; tuned (wear x2.0, 15 s per stop) it
chose softs for both stints. Without the limit it chose one stop (wrong).
(`python scripts/check_race_strategy.py --race-id 2026_22 --circuit losail`,
`runs/strategy_validation/race_checks/2026_22.csv`.)

### Stop count as a probability (experiment, not adopted)

Drivers in the same race split between one and two stops (track position,
traffic, tyre sets left), so a single answer per race has a low ceiling. A
conditional logit (McFadden's discrete-choice model,
`apex.strategy.choice_model`) turns the simulator's expected-time gaps
between the best one-, two- and three-stop plans, and last year's share of
each stop count at the circuit, into probabilities:
`utility[k] = a[k] - beta * gap[k] / 10 s + gamma * log share[k]`. The
constants `a[k]` replace the hand-tuned per-stop cost and `beta`, `gamma`
are fitted, so how far the simulator and last year are trusted is learned.
Every method was fitted on 2024 (176 drivers) and scored on the same 336
test drivers as above (27 races). Ranked probability score (RPS) suits
ordered outcomes: forecasting two stops when it was three costs less than
forecasting one.

| Method (fitted on 2024) | Log loss | RPS | Most likely count right |
|---|---:|---:|---:|
| Base rate (2024 shares) | 0.945 | 0.166 | 33.3% |
| Last year's shares, shrunk to the base rate | 0.849 | 0.143 | 59.2% |
| Tuned simulator's single answer, chance of being right fitted (69%) | 0.846 | **0.130** | **68.8%** |
| Logit, last year only | 0.823 | 0.137 | 58.0% |
| Logit, simulator times only | 0.881 | 0.154 | 60.4% |
| Logit, simulator times + last year | **0.808** | 0.137 | 64.3% |

- The full logit has the lowest log loss, but no gain is established:
  against the tuned single answer -0.038 (95% interval -0.168 to +0.079),
  against last year's shares -0.041 (-0.145 to +0.064), and its RPS is
  slightly worse than the single answer's (+0.007, -0.011 to +0.025).
  Against the base rate it is -0.137 (-0.261 to +0.002). Adding last year
  to the simulator times is the clearest effect (-0.073, -0.168 to +0.002;
  RPS -0.017, -0.037 to -0.001).
- The fitted logit chose the untuned wear (scale 1.0, by 2024 likelihood),
  not the hand-tuned x2.0.
- The main problem is a shift between seasons: 50% of 2024 calibration
  drivers stopped twice, 33% of test drivers did (59% once, 8% three or
  more times). Every method fitted on 2024 over-predicts two stops.
- Expanding window (each season fitted on all earlier ones): the full logit
  is best in 2025 (log loss 0.843 against 0.855 for the single answer) and
  third in 2026 (0.686 against 0.658 for the last-year logit and 0.683 for
  last year's shares). Leaving one season out (2024, where the simulator's
  settings were tuned, is never scored): fitted on 2025 alone it scores
  0.699 on 2026 against 0.807 for the single answer; fitted on 2026 alone
  it scores 0.971 on 2025, worse than the single answer (0.852): with 107
  drivers the fit is unstable.
- Not adopted as the published recommendation; the published simulator
  still returns one plan. Files: `runs/strategy_choice/` (`predictions.csv`
  per driver, `summary.json`), `python scripts/strategy_choice.py`.

Files: `runs/strategy_validation/` (`drivers.csv` has every driver's real
and simulated plan; `plan_times.csv` the best expected time at each stop
count; `calibration_grid.csv` the 2024 tuning; `summary.json` the figures
above). `--from-results` re-scores the stored results without simulating;
`--generic-compounds` reproduces the earlier version.

### Pit or stay out under a safety car or VSC

Question: when a safety car (SC) or virtual safety car (VSC) comes out, does
the simulator, set up from that moment with earlier races only, predict which
drivers pit under it better than simple rules? The scoring rule below was
written into `docs/plans/2026-12-22-safety-car-strategy.md` before any
result was seen and was not changed after.
(`python scripts/safety_car_decisions.py`, `apex.strategy.safety_car`.)

Protocol:

- Races: the dry races of 2023-2026 that the strategy validation accepts
  (20 left out: 5 wet or mixed, 7 with wet tyres, 8 red-flagged with tyres
  changed in the stoppage). Periods come from OpenF1 race control
  (`track_status_segments`): an SC from code 4 until the code changes, a VSC
  from 6 through its ending (7). A VSC that becomes a safety car is two
  periods (3 cases, all in training); the VSC window ends on the lap the SC
  window starts, so 16 training stops count as a pit in both. Scoring them
  differently moves (g) minus (d) between -0.030 and -0.006 and changes no
  verdict (upper interval ends +0.006 to +0.045). 83 periods; 16 left out: 10 began on the opening lap
  (a start or first-lap incident, where lap 1 timing is incomplete), 1 had
  no lap timing at its start, and 5 had no eligible driver (all within 5
  laps of the end). None ended in a red flag.
- Correction after the first run (the candidate fix): the first run also
  left out Qatar 2025's lap-7 safety car, under which 16 of the 18
  classified finishers with a matched plan pitted. That was a bug, not a
  rule: the simulator's plans put stops on every second lap, and pitting on
  lap 7 of 57 under the 25-lap stint limit forces the next stop onto exactly
  lap 32, which that grid skipped, so no legal plan pitting that lap was
  found. `candidates` now also tries the laps a stint limit pins a stop to
  and adds such a plan only where the grid left a gap (a stop count, or a
  grid lap for the first stop, with no plan); every other plan, and every
  other driver decision, is exactly as before (the 1,028 earlier rows are
  unchanged to the last digit). The 18 drivers are now in the test set
  (simulator says pit for all 18, gain +11.9 to +12.5 s). Before the
  candidate fix the test set had 591 decisions in 40 periods: (f) minus (d)
  +0.052 (-0.045 to +0.148), (g) minus (d) -0.018 (-0.057 to +0.025); the
  figures below are after it. Verdicts unchanged.
- Drivers: classified finishers on the lead lap when the period started
  (they finish that lap before the leader finishes the next one, from OpenF1
  lap start times), with at least 5 laps left after it, and a real plan from
  `actual_plans`. Left out over all periods: 202 not classified, 121 lapped,
  44 with a missing lap start time, 20 with fewer than 5 laps left, 40
  without a matched plan (before the candidate fix also 18 with no legal
  plan pitting that lap or staying out; now none).
- Outcome: a tyre change whose in-lap (Jolpica pit lap matched to an OpenF1
  stint) falls in the driver's window, from the lap they were on when the
  period started to the last lap they started before it ended. Drive-throughs
  and pit-lane passes on the same tyres are not stops.
- Simulator: set up exactly as `validate_strategy.py` does (`race_setup`:
  wear, progress, compound figures and pit loss from earlier races; the pit
  losses match the stored validation to 0.005 s), untuned (wear x1, no stop
  cost), started from the driver's real compound, set age, stops made and
  compounds already run, with the new `RaceState.neutralised_laps`: this lap
  and the next k-1 are slow and a stop on them costs `sc_pit_loss_factor`
  (0.45) of the pit loss. k is the median length (laps of the leader) of
  earlier periods of the same kind: 3-4 laps for an SC, 1-2 for a VSC (the
  simulator's default 4 for the first period of each kind). Gain = best
  expected time with no stop in those k laps minus best expected time
  pitting this lap (300 draws, seed 0).
- Methods, fitted on 2023-2024 and scored on 2025-2026: (a) always pit,
  (b) pit if no stop made yet, (c) pit if set age >= k (k = 6 laps, by
  training log loss), (d) logistic regression on set age, stops made,
  fraction of the race left and SC versus VSC, (e) the simulator (pit if
  gain > 0), (f) a logistic on the gain, (g) a logistic on the gain plus
  (d)'s features. A yes/no rule's probability is its training pit rate for
  each answer (add-one smoothed); accuracy takes its own answer, and p >= 0.5
  for the logistic fits. Intervals resample races (2000 rounds, seed 0).
- Training: 437 driver decisions in 26 periods (14 SC, 12 VSC) of 17 races;
  36.8% pitted (SC 43.8%, VSC 28.4%). Test: 609 decisions in 41 periods
  (15 SC, 26 VSC) of 25 races; 35.0% pitted (SC 55.1%, VSC 22.4%). The
  simulator says pit for 48.4% of test decisions. (Before the candidate fix:
  591 decisions in 40 periods of 24 races, 33.3% pitted, simulator 46.9%.)

| Method (test, 609 decisions) | Log loss | Brier | Accuracy |
|---|---:|---:|---:|
| (a) always pit | 0.648 (0.600 to 0.706) | 0.228 (0.204 to 0.256) | 35.0% (25.9 to 45.8) |
| (b) pit if no stop made yet | 0.638 (0.588 to 0.695) | 0.224 (0.201 to 0.250) | 56.8% (45.2 to 67.6) |
| (c) pit if set age >= 6 laps | 0.572 (0.510 to 0.627) | 0.200 (0.173 to 0.222) | 61.4% (52.4 to 71.8) |
| (d) logistic: set age, stops, race left, SC/VSC | 0.491 (0.415 to 0.568) | 0.159 (0.129 to 0.189) | 76.0% (68.4 to 82.4) |
| (e) simulator: pit if gain > 0 | 0.537 (0.448 to 0.624) | 0.180 (0.144 to 0.215) | 72.7% (65.8 to 79.9) |
| (f) logistic on simulator gain | 0.529 (0.427 to 0.646) | 0.171 (0.131 to 0.214) | 77.2% (69.9 to 84.4) |
| (g) logistic on gain + (d) features | **0.466** (0.382 to 0.557) | **0.149** (0.116 to 0.185) | **78.2%** (71.7 to 84.4) |

Paired against the best baseline by test log loss, (d):

| Method minus (d) | Log loss | Brier | Accuracy (points) |
|---|---:|---:|---:|
| (a) always pit | +0.157 (+0.070 to +0.256) | +0.069 (+0.034 to +0.109) | -41.1 (-53.5 to -25.7) |
| (b) pit if no stop made yet | +0.147 (+0.067 to +0.235) | +0.065 (+0.034 to +0.099) | -19.2 (-32.9 to -6.7) |
| (c) pit if set age >= 6 laps | +0.081 (+0.010 to +0.154) | +0.041 (+0.010 to +0.072) | -14.6 (-25.8 to -2.0) |
| (e) simulator: pit if gain > 0 | +0.046 (-0.035 to +0.121) | +0.021 (-0.011 to +0.049) | -3.3 (-10.9 to +6.3) |
| (f) logistic on simulator gain | +0.038 (-0.056 to +0.134) | +0.012 (-0.022 to +0.043) | +1.1 (-4.2 to +9.3) |
| (g) logistic on gain + (d) features | -0.025 (-0.065 to +0.019) | -0.010 (-0.025 to +0.005) | +2.1 (-2.3 to +8.9) |

Before the candidate fix (591 decisions), the same comparison was: (d) log
loss 0.482, (f) 0.533, (g) 0.464; (e) minus (d) +0.056 (-0.030 to +0.131),
(f) minus (d) +0.052 (-0.045 to +0.148), (g) minus (d) -0.018 (-0.057 to
+0.025).

Verdicts, as worded by the rule:

- That the simulator adds information is not established: the paired 95%
  interval of (g) minus (d) test log loss (-0.065 to +0.019) is not entirely
  below zero.
- That the simulator is better than simple rules is not established: (f)
  scores worse than the best of (a)-(d), the logistic regression (d), by
  +0.038 (-0.056 to +0.134).

Reading: the simulator's call carries real signal (it beats "always pit",
"pit if no stop yet" and the set-age rule on its own, and its answer is
right for 83% of SC and 66% of VSC test decisions), but a regression on the
same state, which learns that SC periods and older tyres mean stops, does as
well or better, and the gain adds little on top (in (g) the gain's weight
falls from 0.17 to 0.08 per second). The simulator over-calls stops (124
false pits against 42 missed among 609 test decisions), and 113 of the 124
false pits are under a VSC: the simulator gives a VSC the same slowdown
(1.35) and pit-loss factor (0.45) as a safety car, which overstates what a
VSC stop saves. It also knows nothing of track position.
Files: `runs/safety_car_decisions/` (`rows.csv` one row per driver decision
with state, gain, outcome and every method's probability; `events.csv`
every period and why any was left out; `summary.json` all figures, counts
and the verdicts). `--from-rows` re-scores the stored rows.

## Forecasts

Updated 28 November 2026 (recomputed after the review fixes). The feature
table ends at round 19 (Mexico City). Rounds 20 (São Paulo) and 21 (Las
Vegas) are added from their official classifications and qualifying times
(Jolpica API) through `--extra-results`, so they feed prior-race form and
qualifying pace but no practice pace. Lap timing from FastF1 now needs an
F1TV account, so no laps were processed.

How the pre-weekend (form-only) forecasts did:

| Round | Forecast top three | Result |
|---|---|---|
| 20, São Paulo | VER 35.8%, ANT 25.2%, LEC 10.7% (NOR 5.6%) | NOR, VER, HAD |
| 21, Las Vegas | VER 30.1%, ANT 22.0%, NOR 12.2% | VER, NOR, PIA |
| 22, Qatar | VER 41.2%, NOR 14.7%, ANT 14.7% | ANT, RUS, PIA |

Replayed after qualifying (actual grid and qualifying times, data through
round 20), the Las Vegas forecast becomes VER 75.7%, ANT 10.3%, RUS 8.2%
(Antonelli took pole but started sixth after a penalty). With the practice
columns this race lacks filled with the training median instead of left out
(the code before 29 November, see below), it gives VER 70.9%, RUS 10.8%,
ANT 10.1%. Reproduce with `python scripts/race_weekend.py
--race-id 2026_21 --grid ANT=6`. Forecasts made after
qualifying are the model's evaluated mode; pre-weekend ones are much weaker.

Round 22, Qatar (pre-weekend, form only, data through round 21):

| | 1st | 2nd | 3rd | 4th | 5th |
|---|---|---|---|---|---|
| Win probability | VER 41.2% | NOR 14.7% | ANT 14.7% | RUS 9.1% | LEC 6.3% |

Round 22, Qatar after qualifying (grid RUS, ANT, NOR, PIA, HAD, VER, LEC,
LIN, HAM, LAW; no penalties announced when it was made). Jolpica had published
the qualifying order but not the lap times, and there is no practice data, so
the forecast uses the grid and prior form only:

| Driver | Grid | Win | Podium | Points | Expected finish |
|---|---:|---:|---:|---:|---:|
| Russell | 1 | 37.0% | 75.9% | 100% | 2.5 |
| Antonelli | 2 | 34.8% | 73.8% | 100% | 2.6 |
| Norris | 3 | 12.5% | 47.0% | 99.9% | 3.9 |
| Verstappen | 6 | 9.4% | 40.4% | 99.7% | 4.2 |
| Piastri | 4 | 2.5% | 18.6% | 96.9% | 5.9 |
| Hadjar | 5 | 2.3% | 17.4% | 95.9% | 6.1 |

**Result (29 November):** Antonelli won from second, ahead of Russell,
Piastri, Verstappen and Norris. Scored against it:

| | After qualifying | Pre-weekend |
|---|---:|---:|
| Winner's probability (rank among drivers) | 34.8% (2nd) | 14.7% (3rd) |
| Winner log loss | 1.06 | 1.92 |
| Top-3 by podium probability that finished top 3 | 2 of 3 (missed PIA, 18.6%) | 1 of 3 |
| Top 10 by points probability that scored | 9 of 10 (LIN retired, BOR scored) | 9 of 10 |
| Rank correlation, expected vs actual finish (19 classified finishers) | 0.96 | 0.92 |

The post-qualifying log loss (1.06) is in line with the walk-forward
average (1.13); picking the pole-sitter, Russell, would have been wrong. One
race cannot confirm or refute the model; it is listed so every published
forecast is scored.

Weekend inputs the whole field lacks are left out of the model for that
forecast (listed in `summary.json` as `missing_weekend_inputs`) rather than
filled with the training median. Masked backtest on the last 40 races, with
qualifying times, practice columns and the prior track safety-car rate (not
filled for races after the feature table) blanked for the target race only
(uncalibrated winner log loss):

| Model for the blanked race | Log loss | Winner correct |
|---|---:|---:|
| Full model, blanks filled with the median (before) | 1.421 | 52.5% |
| Model without the blanked columns (now) | 1.134 | 55.0% |
| Full model with the real values (reference) | 1.045 | 65.0% |

Leaving them out is better by 0.288 (95% interval 0.202 to 0.369;
`scripts/masked_backtest.py`, per race in
`runs/feature_tests/masked_weekend_inputs.csv`). For Qatar, the code that
filled the blanks gives Antonelli 37.4%, Russell 19.0%, Verstappen 16.4%.
With qualifying times known and only practice and the track rate missing
(the Las Vegas case, `--keep-qualifying`), leaving them out gives 1.039
against 1.115 filled (difference 0.076, 95% interval 0.037 to 0.112; per
race in `runs/feature_tests/masked_practice_inputs.csv`), level with the
full model given the real practice values (1.045). Re-run `race_weekend.py`
once Jolpica adds the qualifying times: the full model then applies.

Championship after round 21, sprints included (the six 2026 sprints are in
`data/manual/sprint_results_2026.csv`), two races left and no sprints
remaining:

| Drivers | Points | | Constructors | Points |
|---|---:|---|---|---:|
| Antonelli | 402 | | Mercedes | 666 |
| Verstappen | 304 | | Ferrari | 517 |
| Hamilton | 267 | | Red Bull Racing | 440 |
| Norris | 264 | | McLaren | 431 |
| Russell | 264 | | Racing Bulls | 114 |
| Leclerc | 250 | | Alpine | 87 |

Both titles are settled (`title_status` clinched for Antonelli and
Mercedes). Verstappen finishes second in all but about 0.1% of simulations
(third in the rest); third place is open between Norris (40%), Russell (32%)
and Hamilton (24%). Completed races count their official points where the
table has them; rounds 20 and 21 and the sprints are scored from classified
positions, so check them against the official standings before quoting them.

Files: `runs/forecast_2026_22/`, `runs/forecast_2026_22_post_qualifying/`,
`runs/season_forecast_2026/`. The stored `runs/forecast_2026_21/` is the
pre-race forecast for that round; `runs/forecast_2026_20/` used only earlier
races but was first committed after the race.
All four stored race forecasts, and the tables above, were made before the
beta map was adopted (18 December 2026) and are kept as published: their win
probabilities are what the current code gives, but their podium, points and
expected-finish figures used the earlier temperature for the places behind
the winner. The championship forecasts use win strengths only and are
unaffected.

To refresh after a race, or after qualifying:

```bash
python scripts/build_race_results.py 2026 --out data/processed/race_results_2026.parquet
python scripts/export_extra_results.py --results data/processed/race_results_2026.parquet --with-qualifying
python scripts/race_weekend.py --race-id 2026_22           # add --grid ANT=6 LEC=PIT for penalties
```

`race_weekend.py` looks up the event, adds every completed race in
`data/manual/`, and uses the grid and qualifying times once qualifying is
published (`runs/forecast_<race>_post_qualifying/`); before that it makes the
form-only forecast (`runs/forecast_<race>/`).

`export_extra_results.py` writes one CSV per race that has official results
but is missing from the feature table
(`race_id, track, driver, team, grid_position, finish_position, status`).
`--entries` takes the starting grid and, optionally, qualifying best laps.
