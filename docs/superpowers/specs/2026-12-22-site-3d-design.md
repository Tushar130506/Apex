# APEX site: 3D airflow hero and lap view — design

Approved by the user on 2026-12-22 from the design canvas
(https://claude.ai/artifact/T2EYt4VYtpj1CrbWHw2ciJ): "Both on the site".

## Intent
Make the showcase site feel alive for people judging the project, without
overselling: a 3D hero (generic car with airflow) and an interactive lap view on
real track outlines with APEX's measured tyre wear.

## Goals
- Hero: three.js generic single-seater, streamlines from an ideal-flow field
  (uniform stream + nose source / tail sink with ground images + rear-wing tip
  swirl), drag to orbit. Caption: an illustration, not CFD.
- Lap view section (`#laps`, before Strategy): five circuits (Losail, Bahrain,
  Suzuka, Monza, Silverstone), car laps the real outline (speed from curvature,
  for show), lap counter, tyre loss vs new from the race-pace study, 30-lap wear
  chart with the other circuits in grey, lost-by-lap-20 and range across races,
  sources credited (f1-circuits, MIT).
- Team replay (user request, 2026-12-22): one dot per team, spaced by each team's
  measured race pace (`pace_gap_pct`) in the latest race at that circuit from
  `runs/race_pace/teams.csv`; dots in approximate team colours (CSS tokens --team-*), user's choice; no pit
  stops, traffic or safety cars, said on the page.
- Numbers and outlines come from `website/data/tracks.json`, exported by
  `scripts/export_site_data.py` from `data/reference/f1-circuits.geojson`,
  `runs/race_pace/circuits.csv`, `runs/track_layout/layouts.csv`; CI drift check
  covers it.

## Non-goals / anti-goals
- No CFD claims, no lap-time simulation claims, no team liveries or logos.
- The page must still work without WebGL or JS: text, numbers and the wear
  table stay readable; 3D is decoration.
- Reduced motion: still frames, no auto-animation.

## Approach
three.js loaded lazily in client components (dynamic import inside an effect),
pure maths in `website/lib/` with unit tests; WebGL failure falls back to the
existing static hero art and a static track outline drawn in SVG.
