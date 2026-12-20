# APEX showcase website: design

## Intent

A public project page for APEX, written for people judging the project
(recruiters, reviewers, other F1 data people) who have never opened the repo.
In about two minutes they should understand what APEX does, how well it
works (with the honest caveats), and how it was built, and then have a
clear path to the code, the full report and the live dashboard.

## Goals

- Lead with what APEX does and its measured results, stated as honestly as
  the README states them (what is and is not statistically established).
- Every number on the site comes from the committed results in `runs/`, not
  hand-typed copies, so the site cannot drift from the report.
- Polished, fast, readable on a phone.
- Deployed on Vercel.

## Non-goals

- Not a live forecasting service for fans; no weekly forecast product.
- No backend, accounts, database or live data feed.
- No replacement for the Streamlit dashboard; the site links to it.

## Anti-goals (a failure even if it works)

- Overselling: dropping the confidence intervals or the "not established"
  caveats, or implying the model beats picking the pole-sitter.
- Using F1, FIA or team logos, team colours as branding, or official-looking
  F1 styling. The look is original: dark, clean, motorsport-inspired.
- Numbers on the site disagreeing with `RACE_MODEL_REPORT.md`.

## Approaches considered

1. **Plain static site built by a Python script, on GitHub Pages.** Least
   tooling; charts mostly the existing PNGs.
2. **Next.js on Vercel (chosen by the user).** Interactive charts and room to
   grow; costs a JavaScript toolchain next to the Python project and a data
   export step.
3. **Restyle the Streamlit dashboard.** Always reads as a data app, slow to
   wake on free hosting; kept as the "try it live" link instead.

## Decided

- **Next.js on Vercel**, in a `website/` folder of this repo (Vercel project
  root directory: `website/`).
- **Data flow:** a Python script, `scripts/export_site_data.py`, reads
  `runs/` and writes small JSON files to `website/data/`. The JSON is
  committed, so the Vercel build needs only Node, not Python or the parquet
  files.
- Audience: showcase (see Intent).

## The site

One long landing page, with sections in this order, plus a nav bar that jumps
between them:

1. **Hero:** "APEX: Formula 1 race forecasting and pit-strategy simulation",
   one plain sentence on what it does, links to GitHub, report and dashboard.
2. **Headline results:** stat cards for winner log loss (1.130 against 1.483),
   winner accuracy (62.4% against 56.4% pole-sitter) and top-three hit rate
   (91.7%), each with its interval and a plain-words verdict (established or
   not).
3. **Calibration:** an interactive chart of predicted against actual win and
   podium rates, rebuilt from the data (hover shows the bin's count), with a
   two-line explanation of why calibration is the point.
4. **A worked example:** the latest stored race forecast (currently
   `forecast_2026_22_post_qualifying`) as a table or bar chart of win, podium
   and points probabilities per driver, labelled clearly as a past example.
5. **Championship:** the stored season forecast as title odds per driver.
6. **Strategy simulator:** the validation table (simulator against baselines)
   and what is and is not established.
7. **Model checks:** the over- and underfitting chart (training against
   next-race loss per variant).
8. **How it works:** the data, features, model, calibration and strategy
   steps, cut down from the README table.
9. **Limitations:** the README's list, kept short and visible.
10. **Footer:** links, data sources (Jolpica, OpenF1, FastF1), and a note
    that it is an independent project not affiliated with Formula 1.

## Left to the builder

- Chart library (Recharts or similar), styling approach (Tailwind or CSS
  modules), fonts and exact visual design within the anti-goals above.
- Which exact fields each JSON file holds, and where the calibration bins
  come from (recompute from `race_predictions.parquet` or read a stored file).
- Falling back to the existing PNGs in `docs/figures/` for any chart whose
  data is not readily available.
- A test that the exported JSON matches the headline figures in the README.
- Deployment: connecting the repo to Vercel needs the user's Vercel account;
  the builder prepares the project so that connecting it is the only step.
