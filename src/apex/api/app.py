"""FastAPI service: strategy recommendation + aero bridge estimate. Run: uvicorn apex.api.app:app"""
from __future__ import annotations
import os
from pathlib import Path

import math

import joblib
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from apex.aero.vehicle_bridge import lap_time_delta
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


def _load_pace() -> ParametricPace:
    """Use the pace fit from a training run: APEX_RUN=runs/<name>. Falls back to labelled default assumptions."""
    run = os.environ.get("APEX_RUN")
    if run and (Path(run) / "model.joblib").exists():
        return joblib.load(Path(run) / "model.joblib")["pace"]
    if run:
        logging.getLogger("apex.api").warning(
            "APEX_RUN=%s has no model.joblib; using default pace assumptions", run)
    return ParametricPace()


PACE = _load_pace()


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


@app.get("/health")
def health():
    return {"status": "ok", "pace_provenance": PACE.fit_provenance}


@app.post("/strategy")
def strategy(r: StrategyRequest):
    try:
        st = RaceState(r.lap, r.total_laps, r.compound, r.tyre_age, r.fuel_kg, r.base_pace,
                       compounds_used=tuple(r.compounds_used))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    a = Assumptions(pit_loss_mean=r.pit_loss_mean, sc_prob_per_race_remaining=r.sc_probability,
                    max_stint_laps=r.max_stint_laps)
    try:
        out = recommend(st, PACE, a, r.n_samples, data_ok=r.data_ok, data_msg=r.data_msg,
                        ood_reasons=r.ood_reasons)
    except ValueError as error:   # e.g. a stint limit no searched plan can meet
        raise HTTPException(status_code=422, detail=str(error)) from error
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
