import numpy as np, pytest
from apex.strategy.pace_model import ParametricPace
from apex.strategy.race_simulator import Assumptions, RaceState, Strategy, candidates, evaluate, is_legal, recommend

ST = RaceState(lap=20, total_laps=55, compound="MEDIUM", tyre_age=18, fuel_kg=65.0, base_pace=88.0)
PACE = ParametricPace()


def test_legality_two_compound_rule():
    a = Assumptions()
    assert not is_legal(Strategy(((25, "MEDIUM"),)), ST, a)
    assert is_legal(Strategy(((25, "HARD"),)), ST, a)
    assert not is_legal(Strategy(((60, "HARD"),)), ST, a)
    assert all(is_legal(s, ST, a) for s in candidates(ST, a))


def test_reproducible_and_paired():
    t1, _ = evaluate(ST, PACE, n=500, seed=1)
    t2, _ = evaluate(ST, PACE, n=500, seed=1)
    assert t1.equals(t2)
    assert t1.prob_best.sum() == pytest.approx(1.0)


def test_cheap_pit_loss_means_pit_early_and_expensive_means_later():
    cheap = evaluate(ST, PACE, Assumptions(pit_loss_mean=8.0), n=600)[0].iloc[0]
    dear = evaluate(ST, PACE, Assumptions(pit_loss_mean=60.0), n=600)[0].iloc[0]
    assert cheap.n_stops >= dear.n_stops


def test_old_tyres_trigger_pit_soon():
    old = RaceState(30, 55, "SOFT", 30, 40.0, 88.0)
    rec = recommend(old, PACE, n=800)
    assert rec["best"].startswith("Pit") and rec["action"] in {"PIT_NOW", "STAY_OUT"}
    assert rec["confidence"] in {"HIGH", "MEDIUM", "LOW"} and rec["would_change_if"] is not None


def test_fallback_on_stale_or_ood():
    r = recommend(ST, PACE, data_ok=False, data_msg="session data incomplete")
    assert r["action"] == "INSUFFICIENT_CONFIDENCE" and "incomplete" in r["reasons"][0]
    r = recommend(ST, PACE, ood_reasons=["tyre_age=70 outside training range"])
    assert r["action"] == "INSUFFICIENT_CONFIDENCE"


def test_pace_model_from_measured_race_pace(tmp_path):
    pace = ParametricPace.from_race_pace(-0.064, 0.11, 0.002, burn_kg_per_lap=1.6)
    assert pace.deg["MEDIUM"] == pytest.approx(0.11) and pace.deg["SOFT"] > pace.deg["MEDIUM"] > pace.deg["HARD"]
    assert pace.fuel_s_per_kg == pytest.approx(0.04) and pace.deg_quad["MEDIUM"] == pytest.approx(0.002)
    path = tmp_path / "circuits.csv"
    path.write_text("circuit,races,progress_s_per_lap,deg_s_per_lap,deg_quad_s_per_lap2\nlosail,2,-0.05,0.08,0.001\n")
    loaded = ParametricPace.for_circuit(str(path), "losail")
    assert loaded.deg["MEDIUM"] == pytest.approx(0.08) and loaded.fit_provenance == "race_pace:losail:2races"
    with pytest.raises(KeyError):
        ParametricPace.for_circuit(str(path), "monaco")


def test_dipping_degradation_curve_becomes_a_floored_line():
    dipping = ParametricPace.from_race_pace(-0.05, -0.1, 0.008)     # 1.2 s lost at 20 laps
    assert dipping.deg["MEDIUM"] == pytest.approx(0.06) and dipping.deg_quad["MEDIUM"] == 0
    improving = ParametricPace.from_race_pace(-0.05, -0.1, 0.002)   # faster with age
    assert improving.deg["MEDIUM"] == 0 and improving.deg_quad["MEDIUM"] == 0


def test_pace_model_for_a_new_circuit_follows_lap_length():
    short, long = ParametricPace.for_lap_length(3.3), ParametricPace.for_lap_length(7.0)
    assert 0 < short.fuel_s_per_kg < long.fuel_s_per_kg
    assert long.fuel_s_per_kg * long.burn_kg_per_lap == pytest.approx(0.0161 * 7.0 - 0.0248)
    assert short.deg == ParametricPace().deg
    with pytest.raises(ValueError):
        ParametricPace.for_lap_length(0)


def test_compounds_already_used_count_for_the_two_compound_rule():
    late = dict(lap=50, total_laps=57, compound="MEDIUM", tyre_age=20, fuel_kg=10.0, base_pace=88.0)
    assert "No stop" not in {s.label(RaceState(**late)) for s in candidates(RaceState(**late))}
    done = RaceState(**late, compounds_used=("HARD",))
    assert "No stop" in {s.label(done) for s in candidates(done)}
    final = RaceState(lap=56, total_laps=57, compound="MEDIUM", tyre_age=30, fuel_kg=2.0, base_pace=88.0,
                      compounds_used=("hard",))
    assert recommend(final, PACE, n=300)["best"] == "No stop"


def test_last_lap_and_single_option_do_not_crash():
    last = RaceState(lap=57, total_laps=57, compound="MEDIUM", tyre_age=30, fuel_kg=1.0, base_pace=88.0)
    rec = recommend(last, PACE, n=200)
    assert rec["best"] == "No stop" and rec["action"] == "STAY_OUT" and rec["expected_gain_vs_second_s"] is None
    only_hard = RaceState(lap=56, total_laps=57, compound="MEDIUM", tyre_age=30, fuel_kg=2.0, base_pace=88.0,
                          available_compounds=("HARD",))
    assert recommend(only_hard, PACE, n=200)["best"] == "Pit L56 -> H"


def test_race_state_rejects_bad_laps_and_wet_compounds_and_normalises_case():
    assert RaceState(lap=1, total_laps=57, compound="medium", tyre_age=0, fuel_kg=100, base_pace=90).compound == "MEDIUM"
    for bad in (dict(lap=58), dict(lap=0), dict(compound="INTERMEDIATE"), dict(tyre_age=-1)):
        with pytest.raises(ValueError):
            RaceState(**{**dict(lap=1, total_laps=57, compound="MEDIUM", tyre_age=0, fuel_kg=100, base_pace=90), **bad})


def test_no_safety_car_sensitivity_also_clears_a_hazard_table():
    from dataclasses import replace
    from apex.strategy.race_simulator import draw
    a = Assumptions(sc_hazard_by_lap=tuple((lap, 0.05) for lap in range(1, 58)))
    st = RaceState(lap=20, total_laps=57, compound="MEDIUM", tyre_age=18, fuel_kg=60, base_pace=88)
    assert (draw(500, st, a)["sc_start"] > 0).mean() > 0.5
    cleared = replace(a, sc_prob_per_race_remaining=0.0, sc_hazard_by_lap=())
    assert (draw(500, st, cleared)["sc_start"] > 0).mean() == 0
    assert "hazard table" in recommend(st, PACE, a, n=300)["explanation"]


def test_api_rejects_bad_requests_with_422():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api.app import app
    client = TestClient(app)
    body = dict(lap=20, total_laps=57, compound="medium", tyre_age=10, fuel_kg=60, base_pace=88, n_samples=200)
    assert client.post("/strategy", json=body).status_code == 200
    for bad in (dict(lap=60), dict(compound="INTERMEDIATE"), dict(n_samples=1)):
        assert client.post("/strategy", json={**body, **bad}).status_code == 422
    last = client.post("/strategy", json={**body, "lap": 57, "compounds_used": ["HARD"]})
    assert last.status_code == 200 and last.json()["best"] == "No stop"


def test_api_serialises_a_no_stop_row_next_to_stopping_strategies():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api.app import app
    client = TestClient(app, raise_server_exceptions=False)
    body = dict(lap=50, total_laps=55, compound="MEDIUM", tyre_age=30, fuel_kg=8, base_pace=88, n_samples=200,
                compounds_used=["HARD"])
    response = client.post("/strategy", json=body)
    assert response.status_code == 200
    rows = response.json()["table"]
    assert any(row["strategy"] == "No stop" and row["first_stop"] is None for row in rows)
    assert any(row["first_stop"] is not None for row in rows)


def test_four_stop_plan_simulates():
    from apex.strategy.race_simulator import Strategy, draw, simulate
    state = RaceState(1, 60, "MEDIUM", 0, 96.0, 90.0)
    a = Assumptions()
    d = draw(200, state, a, seed=3)
    four = Strategy(((12, "HARD"), (24, "MEDIUM"), (36, "HARD"), (48, "SOFT")))
    assert np.isfinite(simulate(four, state, ParametricPace(), a, d)).all()
    assert d["deg_mult"].shape[1] == 7 and d["pit_loss"].shape[1] == 6
    with pytest.raises(ValueError, match="at most"):
        simulate(Strategy(tuple((lap, "HARD") for lap in range(5, 40, 5))), state, ParametricPace(), a, d)


def test_stop_cost_adds_exactly_per_stop():
    from apex.strategy.race_simulator import Strategy, draw, simulate
    state = RaceState(1, 57, "MEDIUM", 0, 91.2, 90.0)
    plan = Strategy(((18, "HARD"), (38, "MEDIUM")))
    base = Assumptions()
    costly = Assumptions(stop_cost_s=7.5)
    d = draw(300, state, base, seed=2)
    assert np.allclose(simulate(plan, state, PACE, costly, d) - simulate(plan, state, PACE, base, d), 15.0)


def test_stint_limit_rules_out_long_stints():
    from apex.strategy.race_simulator import Assumptions, RaceState, Strategy, candidates, is_legal, stint_lengths

    state = RaceState(1, 57, "MEDIUM", 0, 90.0, 90.0)
    one_stop = Strategy(((27, "HARD"),))
    assert stint_lengths(one_stop, state) == [27, 30]
    assert is_legal(one_stop, state, Assumptions())
    limited = Assumptions(max_stint_laps=27)
    assert not is_legal(one_stop, state, limited)
    assert is_legal(Strategy(((11, "HARD"), (35, "HARD"))), state, limited)
    # Laps a used set already has count towards the limit.
    used = RaceState(1, 57, "MEDIUM", 3, 90.0, 90.0)
    assert stint_lengths(Strategy(((25, "HARD"), (50, "HARD"))), used) == [28, 25, 7]
    options = candidates(state, limited, step=3)
    assert options and all(len(plan.stops) >= 2 and max(stint_lengths(plan, state)) <= 27 for plan in options)


def test_stint_limit_adds_stops_when_two_are_not_enough():
    from apex.strategy.race_simulator import Assumptions, RaceState, candidates, stint_lengths

    state = RaceState(1, 57, "MEDIUM", 0, 90.0, 90.0)
    options = candidates(state, Assumptions(max_stint_laps=18), step=3)
    assert options and all(len(plan.stops) == 3 and max(stint_lengths(plan, state)) <= 18 for plan in options)


def test_stint_limit_keeps_a_pit_now_plan_whose_forced_next_stop_is_off_the_grid():
    # Qatar 2025 shape: 57 laps, 25-lap limit, a 6-lap-old set at lap 7. Pitting
    # now forces the next stop onto exactly lap 32 (new set laps 8-32, last set
    # 33-57), which the odd-lap grid from lap 7 does not contain.
    from apex.strategy.race_simulator import Assumptions, RaceState, candidates, is_legal

    state = RaceState(7, 57, "MEDIUM", 6, 70.0, 90.0)
    limited = Assumptions(max_stint_laps=25)
    options = candidates(state, limited, step=2, max_stops=2)
    pit_now = [plan for plan in options if plan.stops and plan.stops[0][0] == 7]
    assert pit_now and {tuple(lap for lap, _ in plan.stops) for plan in pit_now} == {(7, 32)}
    assert all(is_legal(plan, state, limited) for plan in options)
    # First-stop laps the grid already serves keep their grid-only plans.
    assert all(lap % 2 == 1 for plan in options if plan.stops[0][0] != 7 for lap, _ in plan.stops)


def test_stint_limit_with_no_plan_on_the_grid_finds_the_pinned_first_stop():
    # A 21-lap-old set at lap 4 may run to lap 7 at most, and two stops cover
    # the race only with the first on exactly lap 7: not on the even-lap grid.
    from apex.strategy.race_simulator import Assumptions, RaceState, candidates, is_legal

    state = RaceState(4, 57, "MEDIUM", 21, 80.0, 90.0)
    limited = Assumptions(max_stint_laps=25)
    options = candidates(state, limited, step=2, max_stops=2)
    assert options and all(is_legal(plan, state, limited) for plan in options)
    assert {plan.stops[0][0] for plan in options} == {7}


def test_stint_limit_keeps_a_one_stop_plan_whose_only_stop_lap_is_off_the_grid():
    # A 1-lap-old set at lap 9 (57 laps, 25-lap limit) can run to lap 32 and
    # the last set from 33: one stop works only on lap 32, off the odd-lap
    # grid, which on its own offers two-stop plans only.
    from apex.strategy.race_simulator import Assumptions, RaceState, candidates, stops_needed

    state = RaceState(9, 57, "MEDIUM", 1, 70.0, 90.0)
    limited = Assumptions(max_stint_laps=25)
    assert stops_needed(state, limited) == 1
    options = candidates(state, limited, step=2, max_stops=2)
    assert {plan.stops[0][0] for plan in options if len(plan.stops) == 1} == {32}


def test_api_takes_a_stint_limit():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api.app import app
    client = TestClient(app)
    body = dict(lap=1, total_laps=57, compound="MEDIUM", tyre_age=0, fuel_kg=91, base_pace=88, n_samples=200)
    free = client.post("/strategy", json=body).json()
    limited = client.post("/strategy", json={**body, "max_stint_laps": 27}).json()
    assert all(row["n_stops"] >= 2 for row in limited["table"])
    assert free["table"] != limited["table"]
    # A set already over the limit must come off now.
    worn = client.post("/strategy", json={**body, "lap": 30, "tyre_age": 29, "compounds_used": ["HARD"],
                                          "max_stint_laps": 27}).json()
    assert worn["action"] == "PIT_NOW"


def test_stint_limit_needing_too_many_stops_raises_instead_of_no_stop():
    from apex.strategy.race_simulator import Assumptions, RaceState, candidates

    state = RaceState(1, 57, "MEDIUM", 0, 90.0, 90.0)
    with pytest.raises(ValueError):
        candidates(state, Assumptions(max_stint_laps=10))


def test_api_rejects_an_unmeetable_stint_limit():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api.app import app
    body = dict(lap=1, total_laps=57, compound="MEDIUM", tyre_age=0, fuel_kg=91, base_pace=88, n_samples=200,
                max_stint_laps=10)
    assert TestClient(app).post("/strategy", json=body).status_code == 422


def test_degradation_sensitivity_scales_the_assumed_wear(monkeypatch):
    # "degradation x1.3" must mean 1.3 times the assumed wear, not wear scale 1.3:
    # with a wear scale of 2.0 the old code ran the "x1.3" case on milder wear.
    import apex.strategy.race_simulator as simulator
    seen = {}
    original = simulator.evaluate

    def spy(st, pace, a, *args, **kwargs):
        seen.setdefault(a.deg_mult_scale, 0)
        seen[a.deg_mult_scale] += 1
        return original(st, pace, a, *args, **kwargs)

    monkeypatch.setattr(simulator, "evaluate", spy)
    st = RaceState(30, 57, "MEDIUM", 10, 40.0, 90.0, compounds_used=("HARD",))
    simulator.recommend(st, ParametricPace(), Assumptions(deg_mult_scale=2.0), n=200)
    assert sorted(seen) == pytest.approx([1.4, 2.0, 2.6])


def test_stops_needed_counts_a_set_already_over_the_limit_as_pitting_now():
    # A set already past the limit may still come off at the end of this lap
    # (recovery rule), so it covers one lap, not a share of the limit.
    from apex.strategy.race_simulator import stops_needed
    a = Assumptions(max_stint_laps=25)
    st = RaceState(1, 76, "MEDIUM", 30, 100.0, 90.0)
    legal = Strategy(((1, "HARD"), (26, "MEDIUM"), (51, "HARD")))
    assert is_legal(legal, st, a)
    assert stops_needed(st, a) == 3
    assert any(len(plan.stops) == 3 for plan in candidates(st, a, step=5))
    # Within the limit the count is unchanged.
    assert stops_needed(RaceState(1, 57, "MEDIUM", 0, 90.0, 90.0), a) == 2
    assert stops_needed(RaceState(1, 50, "MEDIUM", 0, 80.0, 90.0), a) == 1
    assert stops_needed(RaceState(30, 57, "MEDIUM", 24, 40.0, 90.0), a) == 2
    assert stops_needed(RaceState(57, 57, "MEDIUM", 10, 2.0, 90.0), a) == 0
    # At the limit: pit now, then 25 laps on one set.
    st = RaceState(32, 57, "MEDIUM", 25, 40.0, 90.0)
    assert is_legal(Strategy(((32, "HARD"),)), st, a)
    assert stops_needed(st, a) == 1


def _raw_post(client, path, payload):
    # Python's json (and so the server) reads NaN and Infinity; send them as a client could.
    import json
    return client.post(path, content=json.dumps(payload, allow_nan=True),
                       headers={"content-type": "application/json"})


def test_api_rejects_non_finite_numbers_with_422_not_500():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api.app import app
    client = TestClient(app, raise_server_exceptions=False)
    body = dict(lap=20, total_laps=57, compound="MEDIUM", tyre_age=10, fuel_kg=60, base_pace=88, n_samples=200)
    for field in ("base_pace", "fuel_kg", "pit_loss_mean", "sc_probability"):
        for value in (float("inf"), float("nan")):
            response = _raw_post(client, "/strategy", {**body, field: value})
            assert response.status_code == 422, (field, value, response.status_code)
    aero = dict(cd=0.9, cl=3.0, base_cd=0.9, base_cl=3.0)
    for field in aero:
        for value in (float("inf"), float("nan")):
            response = _raw_post(client, "/aero/lap-delta", {**aero, field: value})
            assert response.status_code == 422, (field, value, response.status_code)


def test_api_rejects_a_race_too_long_to_search():
    # The plan search grows with the cube of the laps left: 150 laps took about
    # two minutes and longer races hang the request. No F1 race runs 100 laps.
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api.app import app
    # Boundary cases only, each with almost no laps left to search, so a
    # regressed cap fails at once (200 instead of 422) rather than hanging CI.
    client = TestClient(app)
    body = dict(lap=100, total_laps=101, compound="MEDIUM", tyre_age=0, fuel_kg=100, base_pace=88, n_samples=100)
    assert client.post("/strategy", json=body).status_code == 422
    # 100 laps is allowed.
    body = dict(body, lap=99, total_laps=100, fuel_kg=2)
    assert client.post("/strategy", json=body).status_code == 200


def test_api_aero_rejects_non_physical_drag_and_lift():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apex.api.app import app
    client = TestClient(app, raise_server_exceptions=False)
    aero = dict(cd=0.9, cl=3.0, base_cd=0.9, base_cl=3.0)
    assert client.post("/aero/lap-delta", json=aero).status_code == 200
    for bad in (dict(cd=-1.0), dict(base_cd=0.0), dict(cl=-5.0), dict(base_cl=-5.0)):
        assert client.post("/aero/lap-delta", json={**aero, **bad}).status_code == 422, bad


@pytest.mark.parametrize("assumptions", [
    Assumptions(),
    Assumptions(stop_cost_s=5.0, max_stint_laps=20),
    Assumptions(sc_hazard_by_lap=((12, 0.5), (20, 0.3)), sc_prob_per_race_remaining=0.0),
])
def test_shared_stints_give_the_same_times_as_driving_each_plan(assumptions):
    from apex.strategy.race_simulator import _SharedStints, candidates, draw, simulate
    state = RaceState(10, 45, "MEDIUM", 6, 20.0, 90.0)   # fuel runs out before the end
    pace, draws = ParametricPace(), draw(50, state, assumptions, seed=3)
    shared = _SharedStints(state, pace, assumptions, draws)
    plans = candidates(state, assumptions)
    assert len(plans) > 100
    for plan in plans:
        np.testing.assert_allclose(shared.total(plan), simulate(plan, state, pace, assumptions, draws), rtol=1e-12)


def test_neutralised_now_runs_the_known_laps_slow_and_discounts_a_stop_under_it():
    from dataclasses import replace
    from apex.strategy.race_simulator import draw, simulate
    a = Assumptions(sc_prob_per_race_remaining=0.0, pit_loss_sd=0.0)
    green = RaceState(20, 22, "MEDIUM", 10, 5.0, 90.0, compounds_used=("HARD",))
    neutral = replace(green, neutralised_laps=3)   # laps 20, 21 and 22 behind the safety car
    d = draw(40, neutral, a, seed=1)
    slow = 3 * 90.0 * a.sc_slowdown
    np.testing.assert_allclose(simulate(Strategy(), neutral, PACE, a, d), slow)
    np.testing.assert_allclose(simulate(Strategy(((20, "SOFT"),)), neutral, PACE, a, d),
                               slow + a.pit_loss_mean * a.sc_pit_loss_factor)
    # Without the neutralisation the stop costs the full pit loss and laps are raced.
    assert simulate(Strategy(((20, "SOFT"),)), green, PACE, a, d).min() > 3 * 80 + a.pit_loss_mean - 1
    assert not np.allclose(simulate(Strategy(), green, PACE, a, d), slow)


def test_neutralised_now_ends_after_the_known_laps():
    from dataclasses import replace
    from apex.strategy.race_simulator import draw, simulate
    a = Assumptions(sc_prob_per_race_remaining=0.0, pit_loss_sd=0.0)
    state = RaceState(20, 40, "MEDIUM", 10, 30.0, 90.0, neutralised_laps=2)
    d = draw(30, state, a, seed=2)
    # A stop on the third lap (22) is after the neutralisation: full pit loss.
    inside = simulate(Strategy(((21, "HARD"),)), state, PACE, a, d)
    outside = simulate(Strategy(((22, "HARD"),)), state, PACE, a, d)
    assert (outside - inside).mean() > 0.5 * a.pit_loss_mean * (1 - a.sc_pit_loss_factor)
    with pytest.raises(ValueError):
        replace(state, neutralised_laps=-1)


@pytest.mark.parametrize("assumptions", [Assumptions(), Assumptions(max_stint_laps=20)])
def test_shared_stints_match_driving_each_plan_when_neutralised_now(assumptions):
    from apex.strategy.race_simulator import _SharedStints, candidates, draw, simulate
    state = RaceState(10, 45, "MEDIUM", 6, 20.0, 90.0, neutralised_laps=4)
    pace, draws = ParametricPace(), draw(50, state, assumptions, seed=3)
    shared = _SharedStints(state, pace, assumptions, draws)
    for plan in candidates(state, assumptions):
        np.testing.assert_allclose(shared.total(plan), simulate(plan, state, pace, assumptions, draws), rtol=1e-12)
