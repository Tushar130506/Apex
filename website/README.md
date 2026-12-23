# APEX showcase site

A one-page Next.js 15 site (static export) for APEX. Every figure on it comes
from `website/data/*.json`, which is exported from the committed results in
`runs/`. Building the site needs Node only.

## Regenerate the data

From the repo root (Python with the project installed):

```bash
python scripts/export_site_data.py
```

This reads `runs/` and rewrites `website/data/` (all but
`track_models.json`). It stops with a message naming
the path if a result file is missing. Commit the changed JSON; CI fails if it
drifts from `runs/`. Use `--runs` and `--out` to point at other folders.

The 3D track models in `data/track_models.json` are built separately from
OpenF1 car positions (cached under `data/raw/openf1`):

```bash
OMP_NUM_THREADS=1 python scripts/build_track_models.py
```

## Run locally

```bash
cd website
npm ci
npm run dev        # http://localhost:3000
npm test           # unit and component tests
npm run build      # static site in website/out
```

Optional phone/desktop check of the built site (needs Playwright installed
separately; it is not a dependency of this package):

```bash
node scripts/smoke.mjs [screenshot-dir]
```

It checks 375 px and 1280 px widths for horizontal overflow, the section
ids, console errors and the headline figure, and writes `smoke-375.png` and
`smoke-1280.png`. Without an argument they go to `website/.smoke/`.

## Deploy on Vercel

1. Import the GitHub repository in Vercel.
2. Set **Root Directory** to `website`.
3. Framework preset: **Next.js**. No environment variables are needed.
4. Deploy. Vercel's default Node, 20 or newer, per `engines` in `package.json`.

Once the Streamlit dashboard is hosted, set `DASHBOARD_URL` in
`website/lib/links.ts` to show its button.
