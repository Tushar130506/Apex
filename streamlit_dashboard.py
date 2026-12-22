#!/usr/bin/env python
"""User-facing APEX dashboard: forecasts and results from ``runs/``, laps from ``data/processed``.

Everything but the lap tabs works on a fresh clone. Predictions shown here
are stored ones; make a new one with ``scripts/predict_race.py``.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from apex import reporting
from apex.schemas.contracts import validate_laps

ROOT = Path(__file__).parent
PROCESSED = Path(os.environ.get("APEX_PROCESSED", ROOT / "data" / "processed"))
LAP_COMMAND = "python scripts/build_dataset.py season {season} --source openf1 --sessions all"

# Fixed order, so a driver keeps the colour of their place in the selection.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
COMPOUNDS = {"SOFT": "#e34948", "MEDIUM": "#eda100", "HARD": "#8a8984", "INTERMEDIATE": "#008a17",
             "WET": "#257de0", "UNKNOWN": "#d5d4cf"}

st.set_page_config(page_title="APEX Race Intelligence", page_icon="🏁", layout="wide",
                   initial_sidebar_state="expanded")


# --- data ------------------------------------------------------------------

def lap_signature() -> tuple[tuple[str, int], ...]:
    return tuple((str(path), path.stat().st_mtime_ns) for path in sorted(PROCESSED.glob("laps_*.parquet")))


@st.cache_data(show_spinner="Reading lap files...")
def lap_seasons(signature: tuple[tuple[str, int], ...]) -> dict[int, list[str]]:
    """Season -> files holding its laps. Reads one column per file, so the first page is quick."""
    found: dict[int, list[str]] = {}
    for path, _ in signature:
        try:
            seasons = pq.read_table(path, columns=["season"])["season"].unique().to_pylist()
        except (OSError, ValueError, KeyError):   # a damaged or foreign file must not stop the page
            continue
        for season in seasons:
            found.setdefault(int(season), []).append(path)
    return found


# Shared between reruns without copying: treat the result as read-only.
@st.cache_resource(show_spinner="Loading lap data...", max_entries=6)
def load_season(signature: tuple[tuple[str, int], ...], season: int) -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in lap_seasons(signature).get(season, [])]
    if not frames:
        return pd.DataFrame()
    laps = pd.concat(frames, ignore_index=True)
    laps = laps[laps["season"].eq(season)].drop_duplicates(["session_id", "driver", "lap_no"])
    laps["valid"] = laps["valid"].fillna(False).astype(bool)
    return reporting.with_session(validate_laps(laps))


@st.cache_data(show_spinner="Summarising the season...")
def season_rounds(signature: tuple[tuple[str, int], ...], season: int, predictions_key: int) -> pd.DataFrame:
    return reporting.round_summary(load_season(signature, season), load_predictions(predictions_key))


@st.cache_data(show_spinner="Checking lap quality...")
def quality(signature: tuple[tuple[str, int], ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per season, excluded laps by reason) over every lap file."""
    columns = ["season", "session_id", "driver", "lap_no", "source", "valid", "exclusion_reason", "compound"]
    frames = [pd.read_parquet(path, columns=columns) for path in sorted({p for ps in lap_seasons(signature).values() for p in ps})]
    laps = pd.concat(frames, ignore_index=True).drop_duplicates(["session_id", "driver", "lap_no"])
    laps["valid"] = laps["valid"].fillna(False).astype(bool)
    race = laps["session_id"].str.endswith("_Race")
    laps["race_valid"] = laps["valid"].where(race)
    laps["known"] = laps["compound"].ne("UNKNOWN")
    table = laps.groupby("season", as_index=False).agg(
        source=("source", lambda values: ", ".join(sorted({v.split("_")[0] for v in values.unique()}))),
        sessions=("session_id", "nunique"), laps=("lap_no", "size"), clean_pct=("valid", "mean"),
        race_clean_pct=("race_valid", "mean"), compound_pct=("known", "mean"))
    for column in ("clean_pct", "race_clean_pct", "compound_pct"):
        table[column] = pd.to_numeric(table[column]) * 100
    reasons = (laps[~laps["valid"]].groupby(["exclusion_reason", "season"]).size().unstack(fill_value=0)
               .rename(columns=str).reset_index())
    return table, reasons


def predictions_key() -> int:
    path = ROOT / "runs" / "race_order_walk_forward" / "race_predictions.parquet"
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_data(show_spinner="Loading race predictions...")
def load_predictions(key: int) -> pd.DataFrame:
    return reporting.race_predictions(ROOT / "runs")


# --- small helpers ---------------------------------------------------------

LABELS = {
    "driver": "Driver", "team": "Team", "current_points": "Points", "expected_final_points": "Expected final",
    "max_possible_points": "Max possible", "title_status": "Status", "season": "Season", "races": "Races",
    "position": "Pos", "points": "Points", "wins": "Wins", "track": "Circuit",
}


def _pct(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column in out:
            out[column] = out[column] * 100
    return out


def _probability(value: object) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "Unavailable"
    return "<0.1%" if 0 < number < 0.001 else f"{number:.1%}"


def _place(value: object) -> str:
    number = pd.to_numeric(value, errors="coerce")
    return "Unknown" if pd.isna(number) else f"P{int(number)}"


def _bar(label: str) -> object:
    return st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.1f%%")


def _number(label: str, form: str = "%.1f") -> object:
    return st.column_config.NumberColumn(label, format=form)


def _standings(table: pd.DataFrame, target=st) -> None:
    target.dataframe(table, hide_index=True, width="stretch",
                     column_config={**LABELS, "points": _number("Points", "%.0f")})


# --- season hub ------------------------------------------------------------

def render_final(final: reporting.SeasonFinal, outlook: reporting.SeasonForecast | None) -> None:
    checked = "Totals match the official standings." if final.matches_official else "Not checked against the official totals."
    st.caption(f"{final.season} final standings after {final.races} races and {final.sprints} sprints. {checked}")
    cards = st.columns(2)
    first, second = final.drivers.iloc[0], final.drivers.iloc[1]
    cards[0].metric("Drivers' champion", f"{first['driver']} ({first['team']})")
    cards[0].caption(f"{first['points']:.0f} points, {int(first['wins'])} wins; {first['points'] - second['points']:.0f} "
                     f"ahead of {second['driver']}")
    first, second = final.constructors.iloc[0], final.constructors.iloc[1]
    cards[1].metric("Constructors' champion", first["team"])
    cards[1].caption(f"{first['points']:.0f} points, {int(first['wins'])} wins; {first['points'] - second['points']:.0f} "
                     f"ahead of {second['team']}")
    left, right = st.columns(2)
    left.markdown("**Drivers**")
    _standings(final.drivers, left)
    right.markdown("**Constructors**")
    _standings(final.constructors, right)
    if outlook is not None and outlook.season == final.season:
        with st.expander(f"History: the forecast stored after {outlook.completed_races} races"):
            table = reporting.outlook_against_final(outlook, final)
            shown = [c for c in ("position", "driver", "team", "current_points", "expected_final_points", "points",
                                 "forecast_error", "win_probability") if c in table]
            st.caption("Made with these races still to run: " + (", ".join(outlook.remaining) or "none") + ".")
            st.dataframe(_pct(table[shown], ["win_probability"]), hide_index=True, width="stretch",
                         column_config={**LABELS, "current_points": _number("Points then", "%.0f"),
                                        "expected_final_points": _number("Forecast final"),
                                        "points": _number("Actual final", "%.0f"),
                                        "forecast_error": _number("Forecast minus actual", "%+.1f"),
                                        "win_probability": _bar("Title chance then")})


def render_scorecard() -> None:
    scores = reporting.forecast_scorecard(ROOT / "runs")
    if scores.empty:
        return
    st.subheader("Real forecasts, scored")
    counted = scores[scores["pre_race"]]
    left_out = scores[~scores["pre_race"]]
    text = (f"{len(counted)} forecasts of {counted['race_id'].nunique()} races were committed to the repository "
            "before the race started, far too few to judge the model; the walk-forward test below does that.")
    if not left_out.empty:
        names = ", ".join(dict.fromkeys(left_out["track"].astype(str)))
        text += (f" **{names}** does not count: git shows its file was saved after the race. It used only earlier "
                 "races, but nothing proves it was made in time.")
    late = counted[counted["mode"].eq("pre-weekend") & ~counted["pre_qualifying"]]
    if not late.empty:
        text += (" The pre-weekend forecast for " + ", ".join(late["track"].astype(str))
                 + " was saved after qualifying had started; it uses no qualifying data.")
    st.caption(text)
    table = scores.assign(counts=scores["pre_race"].map({True: "Yes", False: "No"}),
                          right=scores["winner_correct"].map({True: "✓ right", False: "✗ wrong"}))
    st.dataframe(
        _pct(table[["track", "mode", "saved", "counts", "predicted_winner", "predicted_winner_probability",
                    "actual_winner", "right", "actual_winner_probability", "top3_overlap", "log_loss"]],
             ["predicted_winner_probability", "actual_winner_probability"]),
        hide_index=True, width="stretch",
        column_config={**LABELS, "mode": "Made", "saved": "File saved", "counts": "Counts",
                       "predicted_winner": "Favourite", "predicted_winner_probability": _number("Its chance", "%.1f%%"),
                       "actual_winner": "Winner", "right": "Result",
                       "actual_winner_probability": _number("Winner's chance", "%.1f%%"),
                       "top3_overlap": _number("Podium drivers right", "%d of 3"),
                       "log_loss": _number("Log loss", "%.2f")})


def render_benchmark() -> None:
    bench = reporting.model_benchmark(ROOT / "runs")
    if bench is None:
        return
    st.subheader("Against publicly available kinds of model")
    worse, better = bench.counts.get("APEX worse", 0), bench.counts.get("APEX better", 0)
    open_ = bench.counts.get("not established", 0)
    text = (f"{bench.races} races ({bench.first_race} to {bench.last_race}), every model refitted before each race on "
            f"earlier races only. Of {better + open_ + worse} comparisons APEX is better in {better}, worse in {worse}, "
            f"and in {open_} the races cannot tell (95% interval includes zero).")
    if bench.level_with_apex:
        text += " No difference is established on any metric against: " + ", ".join(bench.level_with_apex) + "."
    st.caption(text)
    formats = {}
    for key, label in bench.labels.items():
        arrow = "↓" if key in bench.lower_is_better else "↑"
        formats[key] = _number(f"{label} {arrow}", "%.1f%%" if key.startswith("winner") and key not in bench.lower_is_better
                               or key == "podium_overlap" else "%.3f")
    percent = [key for key in bench.labels if key == "podium_overlap"
               or (key.startswith("winner") and key not in bench.lower_is_better)]
    st.dataframe(_pct(bench.scores, percent), hide_index=True, width="stretch",
                 column_config={"model": "Model", "uses": "Uses", **formats})
    st.markdown("**Is APEX better?** Verdict per metric")
    marks = {"APEX better": "✓ APEX better", "APEX worse": "✗ APEX worse", "not established": "– not established"}
    verdicts = bench.verdicts.replace(marks)
    st.dataframe(verdicts, hide_index=True, width="stretch", column_config={"model": "Model", **bench.labels})
    if bench.notes:
        with st.expander("Limits of this comparison"):
            st.markdown("\n".join(f"- {note}" for note in bench.notes))


def render_race_forecast(forecasts: list[reporting.RaceForecast]) -> None:
    st.subheader("Race forecast")
    if not forecasts:
        st.info("No race forecast stored yet. Run `python scripts/predict_race.py --race-id <YYYY_round> ...`.")
    else:
        labels = [f"{item.track or item.race_id} ({item.race_id}) · {item.mode}" for item in forecasts]
        chosen = forecasts[st.selectbox("Forecast", range(len(forecasts)), format_func=lambda i: labels[i])]
        cards = st.columns(3)
        top = chosen.table.iloc[0]
        cards[0].metric("Favourite", f"{top['driver']} ({top.get('team', '')})")
        cards[1].metric("Win probability", f"{top['race_probability']:.1%}")
        cards[2].metric("Data through", chosen.trained_through or "-")
        scores = reporting.forecast_scorecard()
        scored = scores[scores["forecast"].eq(Path(chosen.source).name)] if not scores.empty else scores
        if not scored.empty:
            st.caption(f"This race has been run: **{scored['actual_winner'].iloc[0]}** won. The table is the forecast "
                       "as it was stored.")
        if chosen.mode == "pre-weekend":
            st.caption("Pre-weekend forecasts use form only and are much weaker than forecasts made after qualifying.")
        if chosen.later_calibration != "beta":
            st.caption("Made before the podium calibration change (beta map); win probabilities are unaffected, "
                       "podium figures may differ by up to a few points.")
        shown = [c for c in ("driver", "team", "grid_position", "race_probability", "podium_probability",
                             "points_probability", "expected_position")
                 if c in chosen.table and chosen.table[c].notna().any()]
        st.dataframe(
            _pct(chosen.table[shown], ["race_probability", "podium_probability", "points_probability"]),
            hide_index=True, width="stretch",
            column_config={
                "race_probability": st.column_config.ProgressColumn("Win", min_value=0, max_value=100, format="%.1f%%"),
                "podium_probability": st.column_config.ProgressColumn("Podium", min_value=0, max_value=100, format="%.1f%%"),
                "points_probability": st.column_config.ProgressColumn("Points", min_value=0, max_value=100, format="%.1f%%"),
                "grid_position": st.column_config.NumberColumn("Grid", format="P%d"),
                "expected_position": st.column_config.NumberColumn("Expected finish", format="%.1f"),
                **LABELS,
            },
        )


def render_season_hub() -> None:
    """Forecasts, standings, accuracy and race pace from committed ``runs/`` files only."""
    st.header("Season hub")
    st.caption("Built from the results stored in the repository: no lap data or account needed.")
    forecasts = reporting.race_forecasts()
    season = reporting.season_forecast()
    accuracy = reporting.model_accuracy()
    final = reporting.latest_season_final()
    if final is not None and season is not None and season.season > final.season:
        final = None   # a new season is running; its forecast is the news

    if final is None:
        render_race_forecast(forecasts)
    st.subheader("Championship")
    if final is not None:
        render_final(final, season)
    elif season is None:
        st.info("No season forecast stored yet. Run `python scripts/forecast_season.py ...`.")
    else:
        st.caption(f"{season.season}, after {season.completed_races} races; remaining: "
                   + (", ".join(season.remaining) or "none"))
        left, right = st.columns(2)
        driver_cols = [c for c in ("driver", "team", "current_points", "expected_final_points", "win_probability",
                                   "top_three_probability", "max_possible_points", "title_status") if c in season.drivers]
        team_cols = [c for c in ("team", "current_points", "expected_final_points", "win_probability",
                                 "max_possible_points", "title_status") if c in season.constructors]
        title = st.column_config.ProgressColumn("Title", min_value=0, max_value=100, format="%.1f%%")
        left.markdown("**Drivers**")
        left.dataframe(_pct(season.drivers[driver_cols], ["win_probability", "top_three_probability"]),
                       hide_index=True, width="stretch",
                       column_config={**LABELS, "win_probability": title,
                                      "current_points": st.column_config.NumberColumn("Points", format="%.0f"),
                                      "expected_final_points": st.column_config.NumberColumn("Expected final", format="%.0f"),
                                      "max_possible_points": st.column_config.NumberColumn("Max possible", format="%.0f"),
                                      "top_three_probability": st.column_config.ProgressColumn(
                                          "Top three", min_value=0, max_value=100, format="%.1f%%")})
        right.markdown("**Constructors**")
        right.dataframe(_pct(season.constructors[team_cols], ["win_probability"]),
                        hide_index=True, width="stretch",
                        column_config={**LABELS, "win_probability": title,
                                       "current_points": st.column_config.NumberColumn("Points", format="%.0f"),
                                       "expected_final_points": st.column_config.NumberColumn("Expected final", format="%.0f"),
                                       "max_possible_points": st.column_config.NumberColumn("Max possible", format="%.0f")})
        st.caption("`title_status` is from points alone: clinched, contender (still mathematically possible) "
                   "or eliminated.")

    if final is not None:
        render_race_forecast(forecasts)
    render_scorecard()

    st.subheader("How good is the model?")
    if accuracy is None:
        st.info("No evaluation stored. Run `python scripts/evaluate_race_model.py`.")
    else:
        overall = accuracy.overall
        cards = st.columns(4)
        cards[0].metric("Winner accuracy", f"{overall.get('winner_accuracy', float('nan')):.1%}")
        cards[0].caption(f"Picking the pole-sitter: {overall.get('pole_sitter_accuracy', float('nan')):.1%}")
        cards[1].metric("Winner in top three", f"{overall.get('winner_in_top_three', float('nan')):.1%}")
        cards[2].metric("Log loss (lower is better)", f"{overall.get('race_log_loss', float('nan')):.3f}")
        cards[2].caption(f"Grid-only model: {overall.get('grid_only_log_loss', float('nan')):.3f}")
        cards[3].metric("Races scored", int(overall.get("races", 0)))
        cards[3].caption("Each predicted from earlier races only")
        grid = accuracy.versus_grid_log_loss
        if grid:
            st.write(f"Log loss against the grid-only model: {grid['mean_difference']:+.3f} per race "
                     f"(95% interval {grid['ci95_low']:+.3f} to {grid['ci95_high']:+.3f}; negative is better).")
        if accuracy.versus_pole_accuracy_points is not None and accuracy.versus_pole_interval_points:
            low, high = accuracy.versus_pole_interval_points
            st.write(f"Winner accuracy against picking the pole-sitter: {accuracy.versus_pole_accuracy_points:+.1f} "
                     f"points (95% interval {low:+.1f} to {high:+.1f}); not statistically established when the "
                     "interval includes zero.")
        seasons = accuracy.by_season[[c for c in ("season", "races", "winner_accuracy", "pole_sitter_accuracy",
                                                   "winner_in_top_three", "race_log_loss", "grid_only_log_loss")
                                      if c in accuracy.by_season]]
        st.dataframe(
            _pct(seasons, ["winner_accuracy", "pole_sitter_accuracy", "winner_in_top_three"]),
            hide_index=True, width="stretch",
            column_config={**LABELS,
                           "winner_accuracy": st.column_config.NumberColumn("Model accuracy", format="%.1f%%"),
                           "pole_sitter_accuracy": st.column_config.NumberColumn("Pole-sitter", format="%.1f%%"),
                           "winner_in_top_three": st.column_config.NumberColumn("Winner in top three", format="%.1f%%"),
                           "race_log_loss": st.column_config.NumberColumn("Log loss", format="%.3f"),
                           "grid_only_log_loss": st.column_config.NumberColumn("Grid-only log loss", format="%.3f")},
        )
        if not accuracy.win_calibration.empty:
            st.markdown("**Calibration of win probabilities**: drivers given each band, and how often they won")
            calibration = _pct(accuracy.win_calibration, ["predicted", "observed"])
            calibration["band"] = calibration["band"].str.replace("-0.00", "0.00", regex=False)
            st.dataframe(calibration, hide_index=True, width="stretch",
                         column_config={"band": "Predicted band", "rows": "Drivers",
                                        "predicted": st.column_config.NumberColumn("Mean predicted", format="%.1f%%"),
                                        "observed": st.column_config.NumberColumn("Observed", format="%.1f%%")})

    render_benchmark()

    st.subheader("Fuel, track and tyre wear from race laps")
    circuits, teams = reporting.race_pace_tables()
    if circuits.empty:
        st.info("No race-pace measurements stored. Run `python scripts/race_pace_study.py --seasons ...`.")
    else:
        st.caption("Per dry race: lap-time gain per lap (fuel burn plus track grip) and time a 20-lap-old tyre "
                   "has lost. Tyre wear is pulled towards the all-track median for circuits with few races.")
        shown = [c for c in ("track", "races", "progress_s_per_lap", "deg_at_20_laps_s", "deg_at_20_laps_range",
                             "pit_stops_per_race") if c in circuits]
        st.dataframe(circuits[shown], hide_index=True, width="stretch",
                     column_config={"track": "Circuit", "races": "Dry races",
                                    "progress_s_per_lap": st.column_config.NumberColumn("Gain per lap (s)", format="%.3f"),
                                    "deg_at_20_laps_s": st.column_config.NumberColumn("Tyre loss at 20 laps (s)",
                                                                                      format="%.2f"),
                                    "deg_at_20_laps_range": "Range across races (s)",
                                    "pit_stops_per_race": st.column_config.NumberColumn("Pit stops per race",
                                                                                        format="%.1f")})
        if not teams.empty:
            latest = int(teams["season"].max())
            st.markdown(f"**Team race pace, {latest}**: gap to the median team at a 12-lap-old tyre "
                        "(negative is faster) and tyre wear against the median team")
            st.dataframe(teams[teams["season"].eq(latest)].drop(columns="season"), hide_index=True,
                         width="stretch",
                         column_config={"team": "Team", "races": "Races",
                                        "pace_gap_pct": st.column_config.NumberColumn("Pace gap (%)", format="%+.2f"),
                                        "deg_rel_s_per_lap": st.column_config.NumberColumn(
                                            "Wear vs median (s/lap)", format="%+.3f")})

    validation = reporting.strategy_validation()
    if validation is not None and not validation.methods.empty:
        st.subheader("Does the strategy simulator match real races?")
        st.caption(
            f"{validation.races} dry races, {validation.drivers} lead-lap finishers in the test seasons, at circuits "
            "raced the year before. "
            "Each race is simulated from earlier races only, starting each driver on the tyre they really "
            "started on. Tuned on 2024: tyre wear x"
            f"{validation.wear_scale:g}, {validation.stop_cost_s:g} s per stop for rejoining in traffic. "
            "Compound pace and wear are measured from earlier races; Pirelli stint limits (Qatar) are enforced. "
            "Its first-stop timing beats repeating last year by a margin the races establish; its stop-count "
            "lead is not established, and its first-stop compound is no better than always hard; see "
            "RACE_MODEL_REPORT.md."
        )
        st.dataframe(validation.methods, hide_index=True, width="stretch",
                     column_config={"method": "Method",
                                    "stop_accuracy_pct": st.column_config.NumberColumn("Stops right (%)",
                                                                                       format="%.1f"),
                                    "stop_accuracy_range": "95% interval",
                                    "compound_accuracy_pct": st.column_config.NumberColumn(
                                        "First-stop compound right (%)", format="%.1f"),
                                    "first_stop_error_laps": st.column_config.NumberColumn(
                                        "First-stop error (laps)", format="%.1f"),
                                    "first_stop_error_range": "95% interval"})
        if not validation.examples.empty:
            with st.expander("Every test-season driver: real strategy against the simulator's"):
                st.dataframe(validation.examples, hide_index=True, width="stretch",
                             column_config={"race_id": "Race", "circuit": "Circuit", "driver": "Driver",
                                            "actual_plan": "Real stops", "tuned_plan": "Simulator"})

    tests = reporting.feature_tests()
    if not tests.empty:
        st.subheader("Features tested")
        st.caption("Each set was added to the model and both were refitted before every race; a set is adopted "
                   "only if the whole 95% interval of the log-loss difference is below zero.")
        st.dataframe(tests, hide_index=True, width="stretch",
                     column_config={"test": "Test", "features": "Features", "races": "Races",
                                    "log_loss_current": st.column_config.NumberColumn("Current", format="%.3f"),
                                    "log_loss_with_features": st.column_config.NumberColumn("With features",
                                                                                            format="%.3f"),
                                    "difference": st.column_config.NumberColumn("Difference", format="%+.4f"),
                                    "ci95_low": st.column_config.NumberColumn("95% low", format="%+.4f"),
                                    "ci95_high": st.column_config.NumberColumn("95% high", format="%+.4f"),
                                    "verdict": "Verdict"})


# --- prediction, championship, comparison ----------------------------------

def render_prediction(race: pd.DataFrame, title: str, driver: str | None) -> None:
    st.header(title)
    if race.empty:
        st.info("No stored prediction for this race. The walk-forward predictions start in 2021.")
        return
    st.caption(f"Prediction of the published race-order model, made as if on the Saturday night: fitted on the "
               f"{int(race['training_races'].iloc[0])} races before this one and given the starting grid, the "
               "weekend's sessions and earlier form. The results were added afterwards; nothing here was retrained "
               "on them. It was computed later as a test, not published before the race.")
    favourite = race.iloc[0]
    actual = race[race["finish_position"].eq(1)]
    cards = st.columns(4)
    cards[0].metric("Favourite", str(favourite["driver"]))
    cards[0].caption(f"{_probability(favourite['race_probability'])} to win")
    if not actual.empty:
        winner = actual.iloc[0]
        cards[1].metric("Actual winner", str(winner["driver"]))
        cards[1].caption(f"had {_probability(winner['race_probability'])}, "
                         + ("the model's favourite" if winner["driver"] == favourite["driver"]
                            else f"predicted {_place(winner['predicted_position'])}"))
    selected = race[race["driver"].eq(driver)]
    if not selected.empty:
        row = selected.iloc[0]
        cards[2].metric(f"{driver} win / podium", f"{_probability(row['race_probability'])} / "
                                                  f"{_probability(row['podium_probability'])}")
        cards[2].caption(f"Predicted {_place(row['predicted_position'])}, finished {_place(row['finish_position'])}")
        cards[3].metric(f"{driver} grid", _place(row["grid_position"]))
        cards[3].caption(f"Qualifying pace {_place(row['quali_rank'])}, practice pace {_place(row['practice_rank'])}")
    shown = ["predicted_position", "driver", "team", "race_probability", "podium_probability", "points_probability",
             "grid_position", "quali_rank", "practice_rank", "driver_points_fast", "finish_position"]
    st.dataframe(
        _pct(race[[c for c in shown if c in race]], ["race_probability", "podium_probability", "points_probability"]),
        width="stretch", hide_index=True,
        column_config={**LABELS, "predicted_position": _number("Predicted", "P%d"), "race_probability": _bar("Win"),
                       "podium_probability": _bar("Podium"), "points_probability": _bar("Points"),
                       "grid_position": _number("Grid", "P%d"), "quali_rank": _number("Qualifying pace", "P%d"),
                       "practice_rank": _number("Practice pace", "P%d"),
                       "driver_points_fast": _number("Recent points"),
                       "finish_position": _number("Finished", "P%d")})


def render_championship(predictions: pd.DataFrame, season: int) -> None:
    st.header(f"Championship · {season}")
    final = reporting.season_final(season)
    if final is not None:
        render_final(final, reporting.season_forecast())
    else:
        drivers, teams = reporting.grand_prix_points(predictions, season)
        if drivers.empty:
            st.info("No results stored for this season.")
        else:
            st.caption("Grand Prix points only. Sprint points are not in the stored results, so these totals are "
                       "below the official ones in seasons with sprints.")
            left, right = st.columns(2)
            left.markdown("**Drivers**")
            _standings(drivers, left)
            right.markdown("**Constructors**")
            _standings(teams, right)
    odds = reporting.title_odds(season)
    if not odds.empty:
        st.subheader("Title chances through the season")
        st.caption("Drivers' title probability before each round, from a simulation that used only earlier races. "
                   f"Stored for rounds {odds['round'].min()} to {odds['round'].max()}.")
        order = odds.groupby("driver")["win_probability"].max().sort_values(ascending=False).index.tolist()
        _line(odds.assign(chance=odds["win_probability"] * 100), "round", "chance", "Before round", "Title chance (%)",
              order, zero=True, tooltip_format=".1f")


def render_comparison(predictions: pd.DataFrame, season: int) -> None:
    st.header(f"Predicted against actual · {season}")
    rows = predictions[predictions["season"].eq(season)]
    if rows.empty:
        st.info("No walk-forward predictions stored for this season; they start in 2021.")
        return
    st.caption("Every race predicted by the published race-order model from earlier races only.")
    favourites = rows[rows["predicted_position"].eq(1)].set_index("race_id")
    winners = rows[rows["finish_position"].eq(1)].set_index("race_id")
    podium = (rows["predicted_position"].le(3) & rows["finish_position"].le(3)).groupby(rows["race_id"]).sum()
    table = favourites[["round", "track"]].assign(
        favourite=favourites["driver"], chance=favourites["race_probability"] * 100,
        winner=winners["driver"], winner_chance=winners["race_probability"] * 100, podium=podium)
    pole = rows[rows["grid_position"].eq(1)].set_index("race_id")["driver"]
    table["pole"] = pole
    hit = table["favourite"].eq(table["winner"])
    table["result"] = hit.map({True: "✓ right", False: "✗ wrong"})
    cards = st.columns(4)
    cards[0].metric("Winner right", f"{hit.sum()} of {len(table)}")
    cards[0].caption(f"Picking the pole-sitter: {table['pole'].eq(table['winner']).sum()} of {len(table)}")
    cards[1].metric("Winner in predicted top 3", f"{winners['predicted_position'].le(3).sum()} of {len(table)}")
    cards[2].metric("Podium drivers right", f"{table['podium'].mean():.1f} of 3")
    cards[3].metric("Mean chance given to the winner", f"{table['winner_chance'].mean():.0f}%")
    st.dataframe(
        table.sort_values("round")[["round", "track", "favourite", "chance", "winner", "result", "winner_chance",
                                    "pole", "podium"]],
        width="stretch", hide_index=True,
        column_config={**LABELS, "round": "Round", "favourite": "Favourite", "chance": _bar("Its chance"),
                       "winner": "Winner", "result": "Result", "winner_chance": _bar("Winner's chance"),
                       "pole": "Pole-sitter", "podium": _number("Podium drivers right", "%d of 3")})


# --- laps ------------------------------------------------------------------

def _line(frame: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, order: list[str], *,
          zero: bool = False, tooltip_format: str = ".3f", extra: tuple[str, ...] = ()) -> None:
    """One line per driver; missing values leave a gap."""
    base = alt.Chart(frame).encode(
        x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(tickMinStep=1, format="d", grid=False)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=zero)),
        color=alt.Color("driver:N", title=None, sort=order, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=order, range=SERIES[:len(order)])),
        tooltip=[alt.Tooltip("driver:N", title="Driver"), alt.Tooltip(f"{x}:Q", title=x_title),
                 alt.Tooltip(f"{y}:Q", title=y_title, format=tooltip_format),
                 *[alt.Tooltip(field, title=field.split(":")[0].replace("_", " ").capitalize()) for field in extra]])
    chart = base.mark_line(strokeWidth=2) + base.mark_point(size=60, opacity=0) + base.mark_point(
        size=14, filled=True, opacity=0.9)
    st.altair_chart(chart.properties(height=360), width="stretch")


def _compound_scale(present: list[str]) -> alt.Scale:
    return alt.Scale(domain=present, range=[COMPOUNDS[name] for name in present])


def render_stints(session: pd.DataFrame, order: list[str]) -> None:
    table = reporting.stints(session)
    if table.empty:
        st.info("No tyre data for this session.")
        return
    st.subheader("Tyre stints")
    st.caption("One bar per set of tyres, in finishing order. S soft, M medium, H hard, I intermediate, W wet, U unknown.")
    drivers = [name for name in order if name in set(table["driver"])]
    drivers += sorted(set(table["driver"]) - set(drivers))
    present = [name for name in COMPOUNDS if name in set(table["compound"])]
    table = table.assign(start=table["first_lap"] - 1, letter=table["compound"].str[0],
                         middle=(table["first_lap"] - 1 + table["last_lap"]) / 2)
    y = alt.Y("driver:N", sort=drivers, title=None, axis=alt.Axis(labelOverlap=False))
    tooltip = [alt.Tooltip("driver:N", title="Driver"), alt.Tooltip("compound:N", title="Compound"),
               alt.Tooltip("first_lap:Q", title="From lap"), alt.Tooltip("last_lap:Q", title="To lap"),
               alt.Tooltip("start_age:Q", title="Tyre age on its first lap"),
               alt.Tooltip("median_lap_s:Q", title="Median clean lap (s)", format=".3f")]
    base = alt.Chart(table)
    bars = base.mark_bar(height=16, cornerRadius=2, stroke="white", strokeWidth=2).encode(
        x=alt.X("start:Q", title="Lap", axis=alt.Axis(tickMinStep=1, format="d"),
                scale=alt.Scale(domain=[0, int(table["last_lap"].max())], nice=False)),
        x2="last_lap:Q", y=y, tooltip=tooltip,
        color=alt.Color("compound:N", title=None, legend=alt.Legend(orient="top"), scale=_compound_scale(present)))
    letters = base.transform_filter("datum.laps >= 3").mark_text(fontSize=11, fontWeight="bold", color="#1f1f1d").encode(
        x="middle:Q", y=y, text="letter:N", tooltip=tooltip)
    st.altair_chart((bars + letters).properties(height=22 * len(drivers) + 60), width="stretch")


def render_race_laps(laps: pd.DataFrame, race: pd.DataFrame, driver: str | None) -> None:
    kinds = [name for name in ("Race", "Sprint") if laps["session"].eq(name).any()]
    if not kinds:
        return
    kind = st.segmented_control("Session", kinds, default=kinds[0], key="race_kind") if len(kinds) > 1 else kinds[0]
    session = laps[laps["session"].eq(kind or kinds[0])]
    finished = race["driver"].tolist() if race.empty else race.sort_values("finish_position")["driver"].tolist()
    available = set(session["driver"])
    order = [name for name in finished if name in available] + sorted(available - set(finished))
    if kind == "Sprint":   # sprint results are not stored; most laps first, then alphabetical
        order = session.groupby("driver")["lap_no"].max().sort_values(ascending=False, kind="stable").index.tolist()
    st.subheader(f"{kind or kinds[0]} pace, driver against driver")
    default = list(dict.fromkeys([name for name in (driver, *order[:3]) if name in available]))[:3]
    picked = st.multiselect("Drivers", order, default=default, max_selections=len(SERIES), key=f"pace_{laps['race_id'].iloc[0]}_{kind}_{driver}")
    if picked:
        chosen = session[session["driver"].isin(picked)]
        view = chosen[["driver", "lap_no", "lap_time_s", "compound", "tyre_age"]].copy()
        view["lap_time_s"] = view["lap_time_s"].where(chosen["valid"])
        _line(view, "lap_no", "lap_time_s", "Lap", "Lap time (s)", picked, extra=("compound:N", "tyre_age:Q"))
        st.caption("Lower is faster. Gaps are laps left out: pit stops, safety cars, red flags and inaccurate timing.")
        clean = chosen[chosen["valid"]].groupby("driver")["lap_time_s"]
        stops = chosen[chosen["stint_id"].gt(0)].groupby("driver")["stint_id"].nunique() - 1
        table = pd.DataFrame({"laps": chosen.groupby("driver")["lap_no"].max(), "clean": clean.size(),
                              "best": clean.min(), "median": clean.median(), "changes": stops}).reindex(picked)
        table["gap"] = table["median"] - table["median"].min()
        st.dataframe(table.rename_axis("driver").reset_index(), hide_index=True, width="stretch",
                     column_config={**LABELS, "laps": "Last lap", "clean": "Clean laps", "best": _number("Best (s)", "%.3f"),
                                    "median": _number("Median (s)", "%.3f"), "changes": "Tyre changes",
                                    "gap": _number("Median gap (s)", "%+.3f")})
    if kind == "Sprint":
        st.caption("Sprint results are not stored, so drivers are ordered by laps completed.")
    render_stints(session, order)


def render_driver_laps(laps: pd.DataFrame, driver: str) -> None:
    own = laps[laps["driver"].eq(driver)]
    st.subheader(f"{driver}, session by session")
    if own.empty:
        st.info(f"No laps for {driver} at this event.")
        return
    summary = own.assign(_clean=own["lap_time_s"].where(own["valid"])).groupby("session", as_index=False, sort=False).agg(
        laps=("lap_no", "size"), clean=("valid", "sum"), best=("_clean", "min"), median=("_clean", "median"),
        compounds=("compound", lambda values: ", ".join(sorted(set(values) - {"UNKNOWN"}))),
        track=("track_temp", "median"), air=("air_temp", "median"))
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={"session": "Session", "laps": "Laps", "clean": "Clean laps",
                                "best": _number("Best (s)", "%.3f"), "median": _number("Median (s)", "%.3f"),
                                "compounds": "Compounds", "track": _number("Track (°C)"), "air": _number("Air (°C)")})
    sessions = summary["session"].tolist()
    chosen = st.selectbox("Tyre age against lap time in", sessions,
                          index=sessions.index("Race") if "Race" in sessions else len(sessions) - 1)
    points = own[own["session"].eq(chosen) & own["valid"] & own["tyre_age"].gt(0)]
    if points.empty:
        st.info("No clean timed laps with tyre data in this session.")
        return
    present = [name for name in COMPOUNDS if name in set(points["compound"])]
    chart = alt.Chart(points[["lap_no", "tyre_age", "lap_time_s", "compound"]]).mark_point(size=70, filled=True).encode(
        x=alt.X("tyre_age:Q", title="Tyre age (laps)", axis=alt.Axis(tickMinStep=1, format="d", grid=False)),
        y=alt.Y("lap_time_s:Q", title="Lap time (s)", scale=alt.Scale(zero=False)),
        color=alt.Color("compound:N", title=None, legend=alt.Legend(orient="top"), scale=_compound_scale(present)),
        shape=alt.Shape("compound:N", title=None, scale=alt.Scale(
            domain=present, range=["circle", "square", "triangle-up", "diamond", "cross", "triangle-down"][:len(present)])),
        tooltip=[alt.Tooltip("lap_no:Q", title="Lap"), alt.Tooltip("compound:N", title="Compound"),
                 alt.Tooltip("tyre_age:Q", title="Tyre age"), alt.Tooltip("lap_time_s:Q", title="Lap time (s)", format=".3f")])
    st.altair_chart(chart.properties(height=320), width="stretch")
    st.caption("Lap times also fall as fuel burns off, so in a race a rising line understates tyre wear.")


def no_laps(season: int) -> None:
    if season < 2023:
        st.info(f"No lap data for {season}: the open source of lap times starts in 2023.")
    else:
        st.info(f"No lap data for {season} on this computer. Get it, no account needed, with "
                f"`{LAP_COMMAND.format(season=season)}`; then reload this page.")


# --- page ------------------------------------------------------------------

signature = lap_signature()
files = lap_seasons(signature)
key = predictions_key()
predictions = load_predictions(key)
seasons = sorted(set(files) | set(predictions["season"].dropna().astype(int)))

st.title("🏁 APEX Race Intelligence")
if not seasons:
    render_season_hub()
    no_laps(2026)
    st.stop()
st.caption("Choose a season, circuit and driver to see the prediction, the result and the laps behind it.")

with st.sidebar:
    st.header("Choose your view")
    season = st.selectbox("Season", seasons[::-1])
    laps = load_season(signature, season) if season in files else pd.DataFrame()
    known = predictions[predictions["season"].eq(season)][["race_id", "round", "track"]]
    if not laps.empty:
        known = pd.concat([known, laps[["race_id", "round", "track"]]])
    events = known.drop_duplicates("race_id").sort_values("round", ascending=False)
    names = dict(zip(events["race_id"], events["track"].astype(str) + " (round " + events["round"].astype(str) + ")"))
    race_id = st.selectbox("Circuit", list(names), format_func=names.get)
    race = predictions[predictions["race_id"].eq(race_id)]
    event_laps = laps[laps["race_id"].eq(race_id)] if not laps.empty else laps
    result = race.sort_values("finish_position")["driver"].tolist()
    drivers = result + (sorted(set(event_laps["driver"]) - set(result)) if not event_laps.empty else [])
    driver = st.selectbox("Driver", drivers, help="In finishing order")
    st.divider()
    if laps.empty:
        st.caption(f"No lap data for {season}.")
    else:
        st.caption(f"{season} laps: rounds {laps['round'].min()} to {laps['round'].max()}, "
                   f"{laps['session_id'].nunique()} sessions, {len(laps):,} laps.")
    st.caption("A forecast for a race still to come: `apex forecast 2027_1`.")

track = names[race_id].rsplit(" (round", 1)[0]
hub, prediction, championship, compare, lap_tab, overview, data_quality = st.tabs(
    ["Season hub", "Prediction", "Championship", "Compare model", "Laps and tyres", "Season overview", "Data quality"])

with hub:
    render_season_hub()

with prediction:
    render_prediction(race, f"{track} · {season}", driver)

with championship:
    render_championship(predictions, season)

with compare:
    render_comparison(predictions, season)

with lap_tab:
    st.header(f"Laps and tyres · {track} · {season}")
    if laps.empty:
        no_laps(season)
    elif event_laps.empty:
        st.info("No laps for this event in the lap data.")
    else:
        render_race_laps(event_laps, race, driver)
        render_driver_laps(event_laps, driver)

with overview:
    st.header(f"Season overview · {season}")
    if laps.empty:
        no_laps(season)
    else:
        rounds = season_rounds(signature, season, key)
        cards = st.columns(4)
        cards[0].metric("Rounds", f"{len(rounds)}")
        cards[1].metric("Drivers, practice included", f"{laps['driver'].nunique()}")
        cards[2].metric("Sessions", f"{laps['session_id'].nunique()}")
        cards[3].metric("Clean laps", f"{int(laps['valid'].sum()):,}")
        st.dataframe(
            rounds[[c for c in ("round", "track", "favourite", "winner", "race_laps", "median_lap_s", "neutralised_pct",
                                "stops_per_driver", "sessions", "laps") if c in rounds]],
            hide_index=True, width="stretch",
            column_config={**LABELS, "round": "Round", "favourite": "Model's favourite", "winner": "Winner",
                           "race_laps": "Race laps", "median_lap_s": _number("Median race lap (s)", "%.1f"),
                           "neutralised_pct": _number("Laps under safety car or red flag", "%.0f%%"),
                           "stops_per_driver": _number("Tyre changes per driver"), "sessions": "Sessions",
                           "laps": "Laps, all sessions"})
        st.caption("Tyre changes include those made during a red flag. Laps under safety car include virtual ones.")

with data_quality:
    st.header("Data quality and limits")
    if not files:
        no_laps(season)
    else:
        by_season, reasons = quality(signature)
        st.dataframe(by_season, hide_index=True, width="stretch",
                     column_config={"season": _number("Season", "%d"), "source": "Source", "sessions": "Sessions",
                                    "laps": _number("Laps", "%d"), "clean_pct": _number("Clean, all sessions", "%.1f%%"),
                                    "race_clean_pct": _number("Clean, races", "%.1f%%"),
                                    "compound_pct": _number("Compound known", "%.1f%%")})
        st.caption("Practice and qualifying have far fewer clean laps because every run has an out-lap and an in-lap.")
        st.subheader("Why laps are left out")
        st.dataframe(reasons.replace({"exclusion_reason": {
            "pit_lap": "In-lap or out-lap", "no_time": "No lap time", "neutralised": "Safety car or red flag",
            "not_accurate": "Timing not reliable, or first lap after a restart"}}),
            hide_index=True, width="stretch", column_config={"exclusion_reason": "Reason"})
    st.write("Fuel is never published, so any fuel figure here is an estimate from the lap number. Predictions are "
             "stored walk-forward results: each race was predicted from earlier races only.")
