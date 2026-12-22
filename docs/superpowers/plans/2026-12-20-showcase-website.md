# APEX Showcase Website Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A one-page Next.js showcase site for APEX, in `website/`, deployable on Vercel, whose every figure is exported from the committed results in `runs/`.

**Architecture:** A Python exporter (`scripts/export_site_data.py`) reads `runs/` and writes small JSON files to `website/data/`, which are committed. The Next.js app imports that JSON at build time and renders a single static page (`output: "export"`) of server components, with client components only for the interactive charts. Vercel builds `website/` with Node alone.

**Tech Stack:** Python 3.10+ / pandas (exporter, pytest); Next.js 15 App Router, TypeScript, Tailwind CSS v4, Recharts, Vitest (site); Playwright (already installed) for a smoke check.

**Spec:** `docs/superpowers/specs/2026-12-20-showcase-website-design.md`

## Global Constraints

- Site lives in `website/`; Vercel root directory `website/`; build needs Node only (no Python, no parquet at build time).
- Every number on the page comes from `website/data/*.json`, produced by `scripts/export_site_data.py`. No hand-typed figures in TSX.
- Keep every caveat the README gives: each comparison shows its 95% interval and a verdict, "established" only when the interval excludes zero, otherwise "not established".
- No F1, FIA or team logos, no team colours as branding, no official-looking F1 styling. Dark, clean, original look.
- Footer states: "An independent project. Not affiliated with Formula 1, the FIA or any team." and credits Jolpica, OpenF1, FastF1.
- Links: GitHub `https://github.com/Tushar130506/Apex`, report `https://github.com/Tushar130506/Apex/blob/main/RACE_MODEL_REPORT.md`. The dashboard link is a constant `DASHBOARD_URL` in `website/lib/links.ts`; while no deployment exists it is `null` and the button is hidden.
- The race forecast shown is labelled as a past example with its race name and forecast mode.

## Review Focus

1. **Phone width (375 px):** no horizontal scrolling; tables scroll inside their own box. Pinned by the Task 6 Playwright check.
2. **Charts not rendering (JS off or Recharts error):** every chart's numbers are also on the page as a table or text, so nothing is lost. Pinned in Task 4/5 component tests (table present alongside chart).
3. **A clinched championship:** `runs/season_forecast_2026` has ANT `title_status: clinched` and everyone else eliminated, so "title odds" would read 100% / 0%. The section must say "ANT has clinched the title" and show expected final points with the p05–p95 range instead of odds bars. Pinned in Task 4 test.
4. **Sign of the pole-sitter comparison:** `metrics.json` stores `model_vs_pole_sitter_accuracy` as pole minus model (-0.060, -0.143 to 0.015); the site must show model minus pole: +6.0 points, -1.5 to +14.3. Pinned in Task 1 test.
5. **Missing or renamed result file:** the exporter must fail with a message naming the missing path, not write partial JSON. Pinned in Task 1 test.

---

### Task 1: Exporter of site data

**Files:**
- Create: `scripts/export_site_data.py`
- Create: `tests/test_export_site_data.py`
- Create (generated, committed): `website/data/{headline,calibration,race_forecast,season,strategy,fit}.json`

**Interfaces:**
- Produces: `export_site_data(runs: Path, out: Path) -> dict[str, dict]` (returns the payloads it wrote, keyed by file stem); CLI `python scripts/export_site_data.py [--runs runs] [--out website/data]`.
- An interval is always `{"mean": float, "low": float, "high": float, "established": bool}` where `established = low > 0 or high < 0`.
- JSON shapes (later tasks rely on these exact keys):
  - `headline.json`: `{"races": 133, "first_season": 2021, "last_season": 2026, "log_loss": {"model": 1.1298, "grid_only": 1.4833, "difference": Interval}, "winner_accuracy": {"model": 0.6241, "pole_sitter": 0.5639, "difference": Interval}, "winner_in_top_three": 0.9173, "championship": {"checkpoints": 70, "seasons": [2023,2024,2025], "champion_was_favourite": 0.8286}}` from `runs/race_order_walk_forward/metrics.json` and `runs/race_order_championship_walk_forward/wdc_checkpoint_scores.json`.
  - `calibration.json`: `{"win": [Bin], "podium": [Bin]}`, `Bin = {"band": str, "rows": int, "predicted": float, "observed": float}`, only bins with `rows >= 20` (same rule as `scripts/make_figures.py`).
  - `race_forecast.json`: `{"race_id", "track", "mode", "trained_on_races", "drivers": [{"position", "driver", "team", "grid", "win", "podium", "points", "expected_position"}]}` from `runs/forecast_2026_22_post_qualifying/`.
  - `season.json`: `{"season", "completed_races", "remaining": [{"race_id","track"}], "drivers": [{"driver","team","current_points","expected_points","points_p05","points_p95","win_probability","title_status"}]}` from `runs/season_forecast_2026/`.
  - `strategy.json`: `{"races": 27, "drivers": 336, "calibration_seasons": [2024], "stop_count": {name: {"mean","low","high"}}, "first_stop_error_laps": {...}, "compound": {...}, "stop_count_vs_one_stop": Interval, "first_stop_closer_than_last_year": Interval}` from `runs/strategy_validation/summary.json` (`test` block).
  - `fit.json`: `{"variants": [{"variant","in_sample","out_of_sample","minus_published": Interval}]}` from `runs/fit_diagnostics/summary.json` `race_model`.

- [ ] **Step 1: Write the failing tests** in `tests/test_export_site_data.py`, running the exporter on the real `runs/` into `tmp_path`:

```python
def test_headline_matches_readme(tmp_path):
    h = export_site_data(RUNS, tmp_path)["headline"]
    assert h["races"] == 133
    assert round(h["log_loss"]["model"], 3) == 1.130
    assert round(h["log_loss"]["grid_only"], 3) == 1.483
    d = h["log_loss"]["difference"]
    assert (round(d["mean"], 3), round(d["low"], 3), round(d["high"], 3)) == (-0.354, -0.529, -0.183)
    assert d["established"] is True
    assert round(h["winner_accuracy"]["model"] * 100, 1) == 62.4
    assert round(h["winner_in_top_three"] * 100, 1) == 91.7

def test_pole_sitter_difference_is_model_minus_pole(tmp_path):
    d = export_site_data(RUNS, tmp_path)["headline"]["winner_accuracy"]["difference"]
    assert (round(d["mean"]*100, 1), round(d["low"]*100, 1), round(d["high"]*100, 1)) == (6.0, -1.5, 14.3)
    assert d["established"] is False

def test_strategy_matches_readme(tmp_path):
    s = export_site_data(RUNS, tmp_path)["strategy"]
    assert round(s["stop_count"]["simulator_tuned"]["mean"] * 100, 1) == 68.8
    assert round(s["first_stop_error_laps"]["simulator_tuned"]["mean"], 1) == 6.3
    assert s["first_stop_closer_than_last_year"]["established"] is True
    assert s["stop_count_vs_one_stop"]["established"] is False

def test_calibration_drops_small_bins(tmp_path):
    c = export_site_data(RUNS, tmp_path)["calibration"]
    assert c["win"] and all(b["rows"] >= 20 for b in c["win"] + c["podium"])

def test_files_written_and_parse(tmp_path):
    export_site_data(RUNS, tmp_path)
    for stem in ["headline", "calibration", "race_forecast", "season", "strategy", "fit"]:
        json.loads((tmp_path / f"{stem}.json").read_text())

def test_missing_input_names_the_path(tmp_path):
    runs = tmp_path / "runs"; shutil.copytree(RUNS, runs, ignore=shutil.ignore_patterns("*.parquet"))
    (runs / "strategy_validation" / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="strategy_validation/summary.json"):
        export_site_data(runs, tmp_path / "out")
    assert not (tmp_path / "out").exists()
```

(Import the script the way `tests/test_scripts.py` imports scripts; `RUNS = Path(__file__).parents[1] / "runs"`.)

- [ ] **Step 2: Run** `pytest tests/test_export_site_data.py -q`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement** `export_site_data` in `scripts/export_site_data.py`: check every input path exists before writing anything (raise `FileNotFoundError(str(path))`); read CSV/JSON only (no parquet); round floats to 4 decimals; write with `indent=2`. Pole difference: negate `model_vs_pole_sitter_accuracy` mean and swap/negate its bounds.
- [ ] **Step 4: Run** `pytest tests/test_export_site_data.py -q`. Expected: 6 passed.
- [ ] **Step 5: Generate** `python scripts/export_site_data.py`. Expected: six files in `website/data/`.
- [ ] **Step 6: Commit** the script, the test and `website/data/*.json`.

---

### Task 2: Next.js app scaffold, typed data and formatting

**Files:**
- Create: `website/` via `npx create-next-app@15 website --ts --tailwind --app --eslint --no-src-dir --import-alias "@/*" --use-npm`, then trim the starter page.
- Modify: `website/next.config.ts` (`output: "export"`, `images: { unoptimized: true }`)
- Create: `website/lib/data.ts`, `website/lib/format.ts`, `website/lib/links.ts`, `website/lib/format.test.ts`, `website/vitest.config.ts`
- Modify: `website/package.json` (scripts `test: vitest run`), `.gitignore` (add `website/node_modules`, `website/.next`, `website/out`)

**Interfaces:**
- Consumes: the JSON shapes from Task 1.
- Produces:
  - `website/lib/data.ts`: TypeScript types `Interval`, `Headline`, `CalibrationBin`, `Calibration`, `RaceForecast`, `Season`, `Strategy`, `Fit` mirroring Task 1, and exported constants `headline`, `calibration`, `raceForecast`, `season`, `strategy`, `fit` (static JSON imports).
  - `website/lib/format.ts`: `pct(x: number, digits = 1): string` ("62.4%"); `points(x: number, digits = 1): string` for differences ("+6.0 pts", "-1.5 pts"); `signed(x: number, digits = 3): string` ("-0.354"); `interval(i: Interval, f: (x:number)=>string): string` ("95% interval -1.5 pts to +14.3 pts"); `verdict(i: Interval): "Established" | "Not established"`.
  - `website/lib/links.ts`: `GITHUB_URL`, `REPORT_URL`, `DASHBOARD_URL: string | null = null`.

- [ ] **Step 1: Scaffold** with the command above; add `vitest`. Run `npm run build` in `website/`. Expected: build succeeds, `website/out/index.html` exists.
- [ ] **Step 2: Write the failing tests** in `website/lib/format.test.ts`:

```ts
expect(pct(0.62406)).toBe("62.4%");
expect(points(0.0602)).toBe("+6.0 pts");
expect(points(-0.0150)).toBe("-1.5 pts");
expect(signed(-0.35354)).toBe("-0.354");
expect(interval({ mean: 0.06, low: -0.015, high: 0.143, established: false }, points)).toBe("95% interval -1.5 pts to +14.3 pts");
expect(verdict({ mean: -0.35, low: -0.53, high: -0.18, established: true })).toBe("Established");
expect(verdict({ mean: 0.06, low: -0.015, high: 0.143, established: false })).toBe("Not established");
expect(headline.races).toBe(133);   // data import works
```

- [ ] **Step 3: Run** `npm test` in `website/`. Expected: FAIL (functions missing).
- [ ] **Step 4: Implement** `format.ts`, `data.ts`, `links.ts`. `points` takes a fraction and shows percentage points.
- [ ] **Step 5: Run** `npm test`. Expected: PASS.
- [ ] **Step 6: Commit** `website/` (without `node_modules`, `.next`, `out`) and `.gitignore`.

---

### Task 3: Page shell, hero, headline results, footer

**Files:**
- Modify: `website/app/layout.tsx` (metadata title "APEX: F1 race forecasting and pit-strategy simulation", description; fonts via `next/font`), `website/app/globals.css` (theme tokens: dark background, one accent colour, two chart series colours that differ in lightness as well as hue), `website/app/page.tsx`
- Create: `website/components/Nav.tsx`, `Hero.tsx`, `StatCard.tsx`, `HeadlineResults.tsx`, `Footer.tsx`, `Section.tsx`; test `website/components/HeadlineResults.test.tsx` (add `@testing-library/react`, `jsdom`)

**Interfaces:**
- Consumes: `headline`, format helpers, links (Task 2).
- Produces: `Section({ id, title, kicker?, children })` used by Tasks 4–5; section ids `results`, `calibration`, `example`, `championship`, `strategy`, `checks`, `how`, `limits` (the Nav links to these).

Copy: hero headline "APEX", subtitle "Formula 1 race forecasting and pit-strategy simulation", sentence "Win, podium and points probabilities for every driver, and Monte-Carlo pit strategy, each tested only on races it had not seen." Headline section closes with the README's point: "The pole-sitter wins more than half of F1 races, so the model's value is in calibrated probabilities for every driver, not in beating pole on the top pick."

- [ ] **Step 1: Write the failing test**: render `<HeadlineResults />`; expect text "62.4%", "56.4%", "1.130", "1.483", "91.7%", "+6.0 pts", "Not established" (pole comparison) and "Established" (log loss).
- [ ] **Step 2: Run** `npm test`. Expected: FAIL.
- [ ] **Step 3: Implement** the components: three `StatCard`s (log loss, winner accuracy, top-three) each with comparison, interval and verdict badge, plus a fourth for the championship (champion was the favourite at 82.9% of 70 checkpoints, 2023–2025). Footer per Global Constraints. Nav is sticky, collapses to a horizontal scroll on phones.
- [ ] **Step 4: Run** `npm test` and `npm run build`. Expected: PASS, build succeeds.
- [ ] **Step 5: Commit.**

---

### Task 4: Calibration, worked example, championship

**Files:**
- Create: `website/components/CalibrationChart.tsx` (client, Recharts), `CalibrationSection.tsx`, `RaceForecastSection.tsx`, `ChampionshipSection.tsx`; tests `website/components/sections.test.tsx`
- Modify: `website/app/page.tsx`

**Interfaces:**
- Consumes: `calibration`, `raceForecast`, `season`, `Section`, format helpers.

Behaviour:
- Calibration: scatter-with-lines of predicted (x) against observed (y) for win and podium, a dashed diagonal labelled "perfect calibration", tooltip showing band, predicted, observed and number of forecasts. Under it a compact table of the same bins. Series are labelled on the chart (not colour alone).
- Example: heading "A past forecast: {track}, {mode}"; horizontal bars for win probability of the top 10, and a full table (position, driver, team, grid, win, podium, points). Note: "Made from {trained_on_races} earlier races. Shown as an example of output, not a current prediction."
- Championship: if any driver has `title_status === "clinched"`, lead with "{driver} has clinched the {season} title" and show a table of expected final points with p05–p95 range for the top 10; otherwise show title-odds bars from `win_probability`.

- [ ] **Step 1: Write the failing tests**: (a) `CalibrationSection` renders a table with one row per bin in `calibration.win`; (b) `RaceForecastSection` contains "Qatar Grand Prix" and "not a current prediction" and a table row for "RUS"; (c) `ChampionshipSection` with the real `season` contains "ANT has clinched the 2026 title" and no "title odds" heading; (d) `ChampionshipSection` with a fixture where nobody has clinched renders "Title odds".
- [ ] **Step 2: Run** `npm test`. Expected: FAIL.
- [ ] **Step 3: Implement.** `ChampionshipSection` takes `season` as a prop (defaulting to the imported data) so (d) can pass a fixture. Mock `ResizeObserver` in the Vitest setup for Recharts.
- [ ] **Step 4: Run** `npm test` and `npm run build`. Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 5: Strategy, model checks, how it works, limitations

**Files:**
- Create: `website/components/StrategySection.tsx`, `FitChart.tsx` (client), `ChecksSection.tsx`, `HowItWorks.tsx`, `Limitations.tsx`; extend `sections.test.tsx`
- Modify: `website/app/page.tsx`

**Interfaces:**
- Consumes: `strategy`, `fit`, `Section`, format helpers.

Behaviour:
- Strategy: table (rows: simulator tuned on 2024, untuned, repeat last year, always one stop / always hard; columns: stop count right, first stop laps off, compound right) built from `strategy.json`, missing cells "–". Two verdict lines: first stop closer than last year (Established) and stop count vs always one stop (Not established), each with its interval; plus "On compound choice it is no better than always hard."
- Checks: grouped bars of in-sample against out-of-sample log loss per variant, with the published variant highlighted, and a table with `minus_published` and its interval. One-paragraph reading from the README ("No variant is measurably better than the published settings").
- How it works: six steps (Data, Features, Race model, Calibration, Season, Strategy) condensed from the README "How it works" table, one or two sentences each. Static copy is allowed here (no figures in it).
- Limitations: the README's five bullets, verbatim in substance.

- [ ] **Step 1: Write the failing tests**: Strategy renders "68.8%", "6.3" and both verdicts; Checks renders one table row per `fit.variants` entry; Limitations mentions "pole-sitter" and "one car".
- [ ] **Step 2: Run** `npm test`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `npm test` and `npm run build`. Expected: PASS.
- [ ] **Step 5: Commit.**

---

### Task 6: Phone check, CI and Vercel readiness

**Files:**
- Create: `website/scripts/smoke.mjs` (Playwright, uses preinstalled `playwright`), `website/README.md`
- Modify: `.github/workflows/ci.yml` (add a `website` job), `README.md` (a "Website" line under "Try it")

**Interfaces:**
- Consumes: the built `website/out/`.

- [ ] **Step 1: Write** `smoke.mjs`: serve `website/out` with a tiny static server, open it at 375×812 and at 1280×800; assert `document.documentElement.scrollWidth <= window.innerWidth` at both, all eight section ids exist, no console errors, and the text "62.4%" is visible; save `smoke-375.png` and `smoke-1280.png` to the scratch directory for a visual look.
- [ ] **Step 2: Run** `npm run build && node scripts/smoke.mjs` in `website/`. Expected: "smoke ok"; fix any overflow it finds.
- [ ] **Step 3: Add CI job** `website`: checkout, setup-node 22 with npm cache on `website/package-lock.json`, `npm ci`, `npm test`, `npm run build`, working directory `website`. Add to the existing Python job a step `python scripts/export_site_data.py --out /tmp/site && diff -r /tmp/site website/data` so committed JSON cannot drift from `runs/`.
- [ ] **Step 4: Write** `website/README.md`: how to regenerate data, run locally, and deploy (Vercel: import the GitHub repo, set Root Directory to `website`, framework Next.js, no env vars). Add the "Website" line to the root README.
- [ ] **Step 5: Run** `pytest -q` (whole Python suite) and `npm test && npm run build` in `website/`. Expected: all pass.
- [ ] **Step 6: Commit and push.**
