"""FastAPI service: strategy recommendation + aero bridge estimate. Run: uvicorn apex.api.app:app"""
from __future__ import annotations
import os
from pathlib import Path

import joblib
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from apex.aero.vehicle_bridge import lap_time_delta
from apex.strategy.pace_model import ParametricPace
from apex.strategy.race_simulator import Assumptions, RaceState, recommend

app = FastAPI(title="APEX", version="0.1.0")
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


class StrategyRequest(BaseModel):
    lap: int = Field(ge=1); total_laps: int = Field(ge=1); compound: str; tyre_age: int = Field(ge=0)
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
    cd: float; cl: float; base_cd: float; base_cl: float


@app.post("/aero/lap-delta")
def aero_lap_delta(r: AeroRequest):
    return {"est_lap_delta_s": lap_time_delta((r.cd, r.cl), (r.base_cd, r.base_cl)),
            "label": "ESTIMATE from unvalidated generic vehicle model"}
