# Track Models (version 0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every 2026 circuit as a 3D model with real elevation on the website, with sectors, detected corners and APEX's pre-race picks beside the real podium.

**Architecture:** A pure Python module turns one OpenF1 lap (x/y/z positions plus speed) into a compact track model; a script builds all 2026 circuits once (cached OpenF1 calls) and writes `website/data/track_models.json`. A new site section renders the chosen model with three.js (lazy-loaded, as `LapScene` does) and an SVG fallback.

**Tech Stack:** Python 3.10+ (numpy, pandas, existing `apex.ingestion.openf1.fetch`), pytest; Next.js 15, React 19, three 0.188, Tailwind 4, vitest.

**Spec:** `docs/superpowers/specs/2026-12-23-track-models-design.md`

## Global Constraints

- No runtime calls to OpenF1 from the site; data is built once and committed as JSON.
- `website/data/track_models.json` under 1,000,000 bytes.
- Corners are labelled "detected" (from speed minima), never presented as official numbering.
- Height exaggeration factor shown on the page in words (e.g. "height x3").
- No DRS zones, official corner numbers or pit lane in version 0.
- Existing tests keep passing: `OMP_NUM_THREADS=1 python -m pytest -q` and `cd website && npm test`; `npm run build` succeeds.
- The existing `LapSection` (five tracks, team dots, tyre-wear chart) is not changed in behaviour.
- three.js stays dynamically imported (no SSR); WebGL missing or `prefers-reduced-motion` shows a flat SVG outline.
- OpenF1 data is credited in the section (as the site credits other sources); f1-circuits licence notes stay.
- Commit messages end with the two attribution lines given in the session's commit instructions; no model identifiers in repository files.

## Review Focus

- A lap whose position samples have a gap (car data dropout) or start mid-straight: the loop must still close without a visible jump. Test: `test_model_closes_loop_with_gap`.
- A circuit with crossing (Suzuka figure-eight): elevation keeps the bridge above the underpass; no self-intersection "fix" applied. Test: `test_crossing_keeps_heights`.
- A race in the calendar that OpenF1 lists but has no laps, or a race with no clean lap: skipped with a reason in the output's `skipped` list, never a crash. Test: `test_build_skips_race_without_laps`.
- Track picker with 23 entries on a phone width: wraps or scrolls, every button reachable by keyboard; selected state announced (`aria-pressed`). Test: `TrackExplorer.test.tsx` "renders a button per track with aria-pressed".
- Switching tracks quickly must dispose the old three.js scene (no growing GPU memory). Test: scene module test that `buildTrackScene(...).dispose()` disposes geometries (`scene.test.ts` pattern).

---

### Task 1: Track-model geometry (Python, pure)

**Files:**
- Create: `src/apex/site/__init__.py` (empty), `src/apex/site/track_model.py`
- Test: `tests/test_track_model.py`

**Interfaces:**
- Produces:
  - `resample_loop(x, y, z, n: int = 400) -> np.ndarray` shape (n, 3), metres, evenly spaced by arc length on a closed loop, light smoothing (circular moving average, window 5) applied before resampling; input units are OpenF1's (tenths of a metre) divided by 10 by the caller.
  - `detect_corners(distance_m: np.ndarray, speed_kph: np.ndarray, min_gap_m: float = 250.0, max_speed_kph: float = 260.0, min_drop_kph: float = 25.0) -> list[float]` distances (m from the start line) of local speed minima below `max_speed_kph` that are at least `min_drop_kph` below the higher of the surrounding maxima, at least `min_gap_m` apart.
  - `track_model(points_xyz: np.ndarray, sector_fractions: tuple[float, float], corner_distances: list[float]) -> dict` with keys `points` (list of [x, y, z] rounded to 0.1, centred so x/y mean 0 and z min 0; y is OpenF1 y), `length_m` (rounded int), `elevation_m` (max z − min z, 1 decimal), `sectors` ([0, i1, i2] point indices where sectors 2 and 3 start), `corners` (list of {"n": k, "index": i}, k from 1 in lap order).

- [ ] **Step 1: Write failing tests** in `tests/test_track_model.py`:
  - `test_resample_loop_even_spacing`: circle radius 1000 m sampled at 97 uneven angles → 400 points, spacing std/mean < 0.02, first and last point distance ≈ spacing (closed).
  - `test_model_closes_loop_with_gap`: same circle with 15 consecutive samples removed → max gap between consecutive points < 2 × median gap.
  - `test_crossing_keeps_heights`: figure-eight (lemniscate) with z = +10 m on one lobe crossing and 0 on the other → `track_model` keeps both heights at the crossing (two points within 20 m in x/y have z differing by > 8).
  - `test_detect_corners_finds_minima`: synthetic speed trace over 5000 m with dips to 90, 150 and 240 kph (240 only 15 below neighbours) → returns 2 distances within 30 m of the first two dips.
  - `test_track_model_fields`: sector fractions (0.33, 0.66) on a 400-point circle → `sectors == [0, 132, 264]` (round(f*n)), `elevation_m` correct, `length_m` ≈ 2π·1000 within 1%.
- [ ] **Step 2:** `OMP_NUM_THREADS=1 python -m pytest tests/test_track_model.py -q` → FAIL (module missing).
- [ ] **Step 3:** Implement the three functions in `src/apex/site/track_model.py`.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Commit.

### Task 2: Build all 2026 circuits from OpenF1

**Files:**
- Create: `scripts/build_track_models.py`
- Create (generated, committed): `website/data/track_models.json`
- Test: `tests/test_build_track_models.py`

**Interfaces:**
- Consumes: Task 1 functions; `apex.ingestion.openf1.fetch(endpoint, **params)` (cached under `data/raw/openf1`; pass date filters as `**{"date>": start, "date<": end}`); `runs/track_layout/race_circuits.csv` (race_id → circuit); `runs/race_order_walk_forward/race_prediction_actual.csv` (columns `race_id, driver, team, race_probability, finish_position`).
- Produces `website/data/track_models.json`:
  ```json
  {"source": "OpenF1 car positions, one race lap", "height_exaggeration": 3,
   "tracks": [{"id": "spa", "race_id": "2026_10", "name": "Spa-Francorchamps", "lap": {"driver": "VER", "lap": 10},
               "length_m": 7004, "elevation_m": 102.3, "points": [[x,y,z], ...], "sectors": [0,i1,i2],
               "corners": [{"n":1,"index":i}], "forecast": {"picks": [{"driver":"VER","team":"Red Bull Racing","win":0.41}], "podium": ["VER","NOR","LEC"]}}],
   "skipped": [{"race_id": "...", "reason": "..."}]}
  ```
  Tracks in calendar order (race_id round). `forecast.picks` = top 3 by `race_probability` (3 decimals); `podium` = drivers with finish_position 1-3 in order.
- Functions: `CIRCUIT_SESSIONS: dict[str, str]` mapping project circuit id → OpenF1 `circuit_short_name` for the 23 2026 circuits (e.g. `"sepang": "Kuala Lumpur"`, `"losail": "Lusail"`, `"americas": "Austin"`, `"rodriguez": "Mexico City"`, `"madring": "Madring"`); `clean_lap(laps: list[dict]) -> dict | None` (race winner's laps; not lap 1, not pit-out, `lap_duration` within 2% of that driver's median, latest such lap before lap 20 preferred); `build_track(race_id, circuit, session_key) -> dict` (raises `LookupError` with a reason when no laps / no clean lap); `main(argv)` with `--out` (default `website/data/track_models.json`).

- [ ] **Step 1: Write failing tests** with `fetch` monkeypatched (no network):
  - `test_clean_lap_skips_pit_and_slow_laps`: laps list where lap 5 is pit-out and lap 6 is 5% slow → returns lap 7.
  - `test_build_skips_race_without_laps`: fetch returns [] for laps → `main` output has the race in `skipped` with reason containing "no laps", exit code 0.
  - `test_forecast_picks_and_podium`: small CSV → picks top 3 by probability, podium ordered by finish position.
  - `test_output_under_size_limit` (runs on the committed file if present): `website/data/track_models.json` < 1,000,000 bytes and has ≥ 20 tracks.
- [ ] **Step 2:** `OMP_NUM_THREADS=1 python -m pytest tests/test_build_track_models.py -q` → FAIL.
- [ ] **Step 3:** Implement. Sector fractions: from the chosen lap's `duration_sector_1/2` mapped to distance by cumulative time of the location samples. Speed: `car_data` for the same driver and time window, distance by interpolating speed samples onto the location samples' times. Divide OpenF1 x/y/z by 10.
- [ ] **Step 4:** Tests PASS; run `OMP_NUM_THREADS=1 python scripts/build_track_models.py` (network; cached); confirm ≥ 20 tracks, size limit, and Spa elevation 90-115 m, Monza 10-30 m (sanity). Record any skipped races.
- [ ] **Step 5:** Commit script, tests and generated JSON.

### Task 3: Track explorer section on the site

**Files:**
- Modify: `website/lib/data.ts` (types `TrackModel`, `TrackModels`; export `trackModels`)
- Create: `website/components/three/TrackModelScene.tsx` (default export React component; named export `buildTrackScene(T, model, opts) => { scene, camera, dispose }` kept pure enough to test)
- Create: `website/components/TrackExplorer.tsx`, `website/components/TrackExplorer.test.tsx`
- Modify: `website/app/page.tsx` (add section after `LapSection`), `website/components/Nav.tsx` (link "Tracks", id `tracks`), `website/components/Nav.test.tsx` if it pins links
- Test: `website/lib/scene.test.ts` (add dispose test)

**Interfaces:**
- Consumes: `website/data/track_models.json` (Task 2 shape).
- Produces: section id `tracks`, title "Every 2026 circuit in 3D".

- [ ] **Step 1: Write failing tests**
  - `TrackExplorer.test.tsx`: "renders a button per track with aria-pressed" (count = `trackModels.tracks.length`, first pressed); "switching track updates the panel" (click Spa → length and elevation text from JSON shown, podium codes shown); "states height exaggeration and detected corners" (text contains `height x${height_exaggeration}` and "detected").
  - `scene.test.ts`: `buildTrackScene` with a stub `T` (or real three in jsdom without renderer) → `dispose()` calls `dispose` on every created geometry and material.
- [ ] **Step 2:** `cd website && npx vitest run` → new tests FAIL.
- [ ] **Step 3:** Implement. Scene: ribbon (road width 12 m, scaled with the model) built along the points with z → three.js y × exaggeration, coloured by sector (three existing site tokens), thin kerb edge lines, a start/finish bar at index 0, small numbered sprites or dots at corner indices, ground plane shadow-free; camera orbit by pointer drag, wheel/pinch zoom clamped; gentle auto-rotate unless reduced motion. Fallback: SVG outline of x/y (reuse `TrackOutline` styling). Panel: length km, elevation m, detected corners count, "APEX pre-race picks" (driver, team, win %) and "Real podium"; credit line "Shapes and heights: OpenF1 car positions, one race lap."
- [ ] **Step 4:** `npx vitest run` PASS; `npm run lint` clean; `npm run build` succeeds.
- [ ] **Step 5:** Commit.

### Task 4: Docs and checks

**Files:**
- Modify: `README.md` (one paragraph: how to rebuild `track_models.json`), `website/README.md` if it lists sections/data files, `website/scripts/smoke.mjs` only if it enumerates sections.
- [ ] **Step 1:** Update docs; run full Python suite and `npm test`; `npm run build`.
- [ ] **Step 2:** Screenshot the built section at phone and desktop width (Playwright, `deviceScaleFactor: 1`) for the controller to look at; no commit of screenshots.
- [ ] **Step 3:** Commit.
