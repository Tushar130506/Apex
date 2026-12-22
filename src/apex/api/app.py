"""FastAPI service: strategy recommendation + aero bridge estimate. Run: uvicorn apex.api.app:app"""
from __future__ import annotations

from functools import lru_cache
import logging
import math
import os
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from apex import reporting
from apex.aero.vehicle_bridge import lap_time_delta
from apex.strategy.measured_pace import measured_circuits, measured_pace
from apex.strategy.pace_model import ParametricPace
from apex.strategy.race_simulator import Assumptions, RaceState, recommend

app = FastAPI(title="APEX", version="0.1.0")


def _json_safe(value):
    """Non-finite floats as text: JSON has no NaN or Infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    # The default handler echoes the rejected input, so a NaN or Infinity in the
    # request would turn its 422 reply into a 500 while encoding it.
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(error.errors()))})


RUNS = reporting.RUNS
LOG = logging.getLogger("apex.api")


def _run_pace() -> ParametricPace | None:
    """The pace fit of a training run, when APEX_RUN=runs/<name> names one. It overrides the measured pace."""
    run = os.environ.get("APEX_RUN")
    if not run:
        return None
    path = Path(run) / "model.joblib"
    if not path.exists():
        LOG.warning("APEX_RUN=%s has no model.joblib; using the measured pace", run)
        return None
    try:
        pace = joblib.load(path)["pace"]
    except Exception as error:  # noqa: BLE001 - a pickle from other library versions fails in many ways
        LOG.warning("APEX_RUN=%s cannot be loaded (%s); using the measured pace. Train it again with "
                    "scripts/train.py", run, error)
        return None
    improving = sorted(compound for compound, wear in pace.deg.items() if wear < 0)
    if improving:
        LOG.warning("APEX_RUN=%s says %s gets faster with age, which is not tyre wear; its stop advice will be "
                    "poor. Unset APEX_RUN to use the measured pace", run, ", ".join(improving))
    return pace


RUN_PACE = _run_pace()


@lru_cache(maxsize=64)
def _measured(circuit: str | None, runs: Path) -> ParametricPace:
    return measured_pace(circuit, runs)


def pace_for(circuit: str | None = None) -> ParametricPace:
    """APEX_RUN's fit if set, else the measured pace of the circuit (or of all tracks)."""
    return RUN_PACE or _measured(circuit, RUNS)


MAX_TOTAL_LAPS = 100   # no F1 race runs this long; the plan search grows with the cube of the laps left


class StrategyRequest(BaseModel):
    # JSON parsing here accepts NaN and Infinity; refuse them (422) rather than fail on the reply (500).
    model_config = ConfigDict(allow_inf_nan=False)
    lap: int = Field(ge=1); total_laps: int = Field(ge=1, le=MAX_TOTAL_LAPS); compound: str; tyre_age: int = Field(ge=0)
    fuel_kg: float = Field(ge=0); base_pace: float = Field(gt=0)
    compounds_used: list[str] = []   # dry compounds already run in this race (two-compound rule)
    data_ok: bool = True; data_msg: str = "ok"; ood_reasons: list[str] = []
    pit_loss_mean: float = Field(22.0, ge=0); sc_probability: float = Field(0.25, ge=0, le=1)
    n_samples: int = Field(1000, ge=100, le=5000)
    max_stint_laps: int | None = Field(None, ge=1)   # Pirelli stint limit, if the race has one
    circuit: str | None = None   # id from GET /circuits; without one the all-track median pace is used


@app.get("/health")
def health():
    return {"status": "ok", "pace_provenance": pace_for().fit_provenance}


@app.get("/circuits")
def circuits():
    """Circuits the strategy call has measurements for."""
    table = measured_circuits(RUNS)
    return {"circuits": table.round(4).to_dict("records")}


@app.get("/forecast/latest")
def latest_forecast():
    """The newest stored race forecast, with its score once the race has been run."""
    forecasts = reporting.race_forecasts(RUNS)
    if not forecasts:
        raise HTTPException(status_code=404, detail="no race forecast stored; run scripts/predict_race.py")
    latest = forecasts[0]
    drivers = latest.table.astype(object).where(latest.table.notna(), None).to_dict("records")
    scores = reporting.forecast_scorecard(RUNS)
    result = None
    if not scores.empty:
        row = scores[scores["forecast"].eq(Path(latest.source).name)]
        if not row.empty:
            row = row.iloc[0]
            result = {"actual_winner": row["actual_winner"], "winner_correct": bool(row["winner_correct"]),
                      "shown_to_be_pre_race": bool(row["pre_race"])}
    return {"race_id": latest.race_id, "track": latest.track, "mode": latest.mode,
            "trained_through": latest.trained_through, "source": f"runs/{Path(latest.source).name}",
            "drivers": drivers, "result": result}


@app.post("/strategy")
def strategy(r: StrategyRequest):
    circuit = r.circuit.strip().lower() if r.circuit and r.circuit.strip() else None
    try:
        pace = pace_for(circuit)
    except KeyError:
        raise HTTPException(status_code=422, detail=f"no measured race at {r.circuit!r}; GET /circuits lists the "
                            "known ids, or leave circuit out for the all-track median") from None
    try:
        st = RaceState(r.lap, r.total_laps, r.compound, r.tyre_age, r.fuel_kg, r.base_pace,
                       compounds_used=tuple(r.compounds_used))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    a = Assumptions(pit_loss_mean=r.pit_loss_mean, sc_prob_per_race_remaining=r.sc_probability,
                    max_stint_laps=r.max_stint_laps)
    try:
        out = recommend(st, pace, a, r.n_samples, data_ok=r.data_ok, data_msg=r.data_msg,
                        ood_reasons=r.ood_reasons)
    except ValueError as error:   # e.g. a stint limit no searched plan can meet
        raise HTTPException(status_code=422, detail=str(error)) from error
    out["pace_provenance"] = pace.fit_provenance
    out["circuit"] = circuit
    if "table" in out:
        table = out["table"].round(3).astype(object)
        # JSON has no NaN: a "No stop" row has no first stop.
        out["table"] = table.where(table.notna(), None).to_dict("records")
    return out


class AeroRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    cd: float = Field(gt=0); cl: float; base_cd: float = Field(gt=0); base_cl: float   # cl > 0 is downforce


@app.post("/aero/lap-delta")
def aero_lap_delta(r: AeroRequest):
    try:
        delta = lap_time_delta((r.cd, r.cl), (r.base_cd, r.base_cl))
    except ValueError as error:   # lift beyond what the generic model can drive
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"est_lap_delta_s": delta, "label": "ESTIMATE from unvalidated generic vehicle model"}
