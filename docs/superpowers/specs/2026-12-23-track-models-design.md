# Track models for the website (version 0)

## Intent
Turn the site's lap view (five flat outlines) into a track explorer: every
circuit on the 2026 calendar as a real 3D model a visitor can turn and zoom,
tied to what APEX predicted there. It should make the project feel concrete
to a recruiter or an F1 reader in a few seconds, and stay honest: every
shape and number comes from public data or from APEX's stored results.

## Goals (version 0)
- All 2026 calendar circuits, picked from a row of names.
- Each circuit's 3D shape and true elevation from OpenF1 car positions
  (`/v1/location`, x/y/z in tenths of a metre), one clean race lap of one
  car, smoothed and resampled; height exaggerated (stated on the page).
- Start/finish line and the three sectors (from that lap's sector times),
  corner markers detected from speed minima (OpenF1 `/v1/car_data`),
  labelled "detected", not official numbering.
- Side panel: length, elevation range, number of detected corners, and
  for the 2026 race APEX's pre-race top picks (walk-forward win
  probabilities) beside the real podium.
- Existing team dots keep racing round the selected track; existing
  tyre-wear chart stays for the five tracks that have measured wear.
- No WebGL or reduced motion: the flat outline, as today.

## Non-goals / anti-goals
- No live data on the page; no runtime calls to OpenF1. Data is built once
  by a Python script and committed as JSON.
- No official corner numbers, DRS zones or pit lane in version 0 (no
  account-free source; pit lane is a later step).
- Must not make the page slow: total new track data well under 1 MB;
  three.js already loaded lazily.
- Must not break existing site tests, the smoke check or the Python export
  tests.

## Constraints
- Next.js 15 + three.js site in `website/`; data from
  `scripts/export_site_data.py` into `website/data/*.json`.
- OpenF1 reachable without an account; FastF1 is not (401).
- The f1-circuits outline file stays the fallback and licence notes stay.

## Approaches
1. **Telemetry-built 3D models (chosen):** OpenF1 x/y/z of a real lap gives
   true shape and elevation, the same source the project already uses.
2. Flat f1-circuits outlines for all circuits, no elevation: simplest, but
   the models look identical to today's and Spa/Suzuka lose what makes them.
3. Hand-made or downloaded 3D meshes: best looking, but licensing is
   unclear and nothing ties them to the data.

## Left to the builder
Smoothing method, sample count (about 400 points per track), exaggeration
factor, corner-detection thresholds, the panel layout within the existing
site style, and which lap is "clean" (a green-flag lap near median pace,
no pit in or out).
