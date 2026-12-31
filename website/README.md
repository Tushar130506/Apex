# APEX showcase site

A one-page Astro site for APEX, built ahead of time into plain files. Every figure on it comes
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
npm run dev        # http://localhost:4321, updates as you edit
npm test           # checks the types, builds the site, then tests it
npm run preview    # the finished site at http://127.0.0.1:4320, with the real security headers
```

Needs Node 24. If you change packages, make the lock file with the npm version
GitHub uses, or `npm ci` can fail there: `npx npm@11.21.3 install --package-lock-only`.

Optional phone/desktop check of the built site (needs Playwright installed
separately; it is not a dependency of this package):

```bash
node scripts/smoke.mjs [screenshot-dir]
```

It checks 375 px and 1280 px widths for horizontal overflow, the section
ids, console errors and the headline figure, and writes `smoke-375.png` and
`smoke-1280.png`. Without an argument they go to `website/.smoke/`.

## How it is put together

- `app/pages/index.astro` is the page. Everything is written into it when it is
  built; only the parts marked `client:` there send scripts to the browser: the
  opening circuit, the results explorer, the lap replay, the track explorer and
  the car. Each fetches three.js only when it needs it.
- The two charts are drawn as SVG when the site is built.
- `public/_headers` holds the security rules. The build adds the fingerprints of
  the few scripts Astro writes into the page, so no other inline script can run.

## Publish

The site is a Cloudflare Worker called `apex` that holds only files.
`site.config.json` has its address and an `"online"` switch: while that is
`false`, the site has no public address.

```bash
npx cf auth login            # once, in the browser
npm run deploy -- --first    # the first Astro version
npm run deploy               # every later one
npm run deploy -- --offline  # take it down (set "online" to false first)
npm run check-live           # check the live site at any time
```

`deploy` tests, publishes and checks the live site. If the check fails, it puts
the previous version back, or for the first version takes the site offline.

Once the Streamlit dashboard is hosted, set `DASHBOARD_URL` in
`website/lib/links.ts` to show its button.
