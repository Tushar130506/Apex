# APEX website in Astro: design

Status: approved, built and tested on 1 January 2027. Nothing is published yet.
This file lives in the repository of the site it describes.

## What we are doing and why

The owner is moving their four sites to Astro, at addresses they chose. Cubbyfold is done; APEX is next.
The address is `https://apex.byocean.workers.dev`.

## What the site is today

- One page in `E:\Apex\website`, built with Next.js 15 and React 19: 11 linked sections about the F1 forecasting model.
- It has no forms, database, cookies, visitor counts or secret keys. It is plain files once built.
- Its numbers come from nine files in `website/data/`. A Python script makes eight of them from the model's results, and GitHub
  checks that they still match. The ninth, `track_models.json`, is made separately from OpenF1 data.
- It has six 3D scenes, two charts and five sets of buttons.
- All 68 of its tests pass.
- A current browser downloads about 335 KB of scripts (compressed) before the 3D engine, which adds about 190 KB. The charting
  library alone is 142 KB of the 335.
- Its packages have 4 known weaknesses (1 high, 3 moderate). They are in tools used to build the site, not in the files visitors get.
- Its security policy allows scripts written inside the page (`'unsafe-inline'`), because Next.js needs that.
- It is offline: the Cloudflare site `apex` has no address, and the Vercel copy is paused.

## Goals

- The same look, words, numbers, 3D scenes and buttons.
- Fewer scripts: at most 200 KB compressed on first load, not counting the 3D engine.
- A stricter security policy: no scripts written inside the page unless their exact fingerprint is listed.
- 0 known weaknesses in the packages when it is published.
- The page still reads properly without JavaScript or 3D, as it does today.
- The model's Python code, its results and the GitHub check on the numbers keep working untouched.

## Not in this version

- A redesign, new sections, or new claims about the model.
- Supabase, forms, visitor counts or a cookie banner. The site collects nothing, so it needs none of them.
- The Streamlit dashboard and the strategy API. They are separate programs and stay as they are.
- All Ball and Paper Filter.

## It has failed if

- anything goes public before the owner says so;
- a number on the page differs from `website/data/`;
- a 3D scene, button or chart is lost or works worse;
- the Python tests or the check on the numbers break.

## Approaches

| Approach | Trade-off |
| --- | --- |
| Put the whole present page inside Astro as one React piece | Quickest. But visitors would download nearly as much as today, so there is little point in moving |
| **Astro for the page, React only for the interactive parts (recommended)** | Reuses the 3D code that already works and is tested. Visitors still download React, about 60 KB |
| Rewrite everything without React | The smallest page. But the 3D scenes and their controls would have to be rewritten, for the same result on screen and with more risk of breaking something |

## How it works

### The page

- Astro 7.5.6, the version Cubbyfold uses, builds the page ahead of time (`output: 'static'`). No code runs for each visit.
- These become plain Astro with no scripts: the menu, headline results, calibration tables, example forecast, title odds, strategy,
  checks table, method, limits and footer.
- These stay in React: the opening circuit, the results explorer, the car with its tyre buttons, the lap replay and the track explorer.
  Their code moves over with only the Next.js parts replaced. The opening circuit starts at once; the others start as they come near the screen.
- The text and tables inside the React parts are still written into the page when it is built, so they show without JavaScript.
- The opening circuit gets only its own circuit. The full 63 KB of circuit data loads with the track explorer.

### The charts

The calibration and model-check charts are drawn as SVG when the site is built, using the same colours, axes and labels.
The charting library is removed. **This is the one visible change:** today's pop-up box becomes the browser's own small tooltip
on each point or bar. Every figure in the pop-ups is already in the tables under the charts, so nothing is lost.

### Styles and fonts

Tailwind, `tokens.css`, `base.css` and `globals.css` stay. Libre Bodoni and Hanken Grotesk are served from the site itself, as now.

### Small additions

A "page not found" page, `robots.txt`, and the correct address in the page's details for search engines and shared links.

### Security

- `script-src 'self'` plus the fingerprints of the few small scripts Astro adds. `'unsafe-inline'` goes for scripts.
- It stays for styles, because the team colours, bars and React parts set styles directly. That is a much smaller risk.
- All the other protections in `website/public/_headers` stay. The file still works on Cloudflare.

### Hosting

- The new version replaces the offline Cloudflare site `apex`, so the name stays the same. The version there
  now stays in Cloudflare's history, but it is the old Next.js site.
- An `"online"` setting works as in Cubbyfold: while it is `false`, the site has no public address.
- `npm run deploy` tests, publishes and checks the site, and puts the previous version back if the check fails. For this first publish it
  takes the site offline instead.
- Cost: $0. Cloudflare does not charge for or limit visits to plain files.

### Code and GitHub

- The code stays in `E:\Apex\website`, on a branch called `astro-rebuild`. `website/data/` does not move.
- The repository is **public**, so everything committed can be read by anyone. The site needs no keys. The account's email and ID stay out too.
- GitHub's website check changes to: install, look for known weaknesses, test, build. The package list is checked with GitHub's version of npm
  before any push, because that is what failed for Cubbyfold.
- `vercel.json` and the Vercel instructions are removed. The repository's front page links to the paused Vercel address, so that link is
  updated when the site is published.

## Testing

- Every existing check is kept. Tests of React parts run as they are; tests of sections that become Astro read the built page instead.
- New checks: every number and table row matches the present build; the chart points match the data; the page reads without JavaScript;
  the script limit; the security policy; private files are not served; `"online": false` gives no address.
- In a browser, old and new side by side at phone and desktop widths: all six 3D scenes, every set of buttons, the pause button,
  reduced motion, and a browser without 3D.
- The Python tests that cover the site's data.

## Order of work

1. **Build and test on this PC.** Nothing goes public. The owner can try it here.
2. **Commit and push the branch**, when the owner asks.
3. **Publish**, when the owner asks. Then check the live page and update the link on GitHub.
4. **Merge into `main`**, when the owner asks.

## Risks

- **Vercel may still be connected to the repository.** I could not see its settings. GitHub lists no Vercel deployments, so probably not, and
  the project is paused. If it is connected, its builds would fail after the change without affecting the new site. The owner can delete the
  Vercel project once the new site is live.
- **3D differences.** The scenes keep their code, but they start differently under Astro. That is why each one is checked in a browser.
- **The 200 KB limit is a target.** If the build cannot meet it without losing something, I will report the real figure and not cut features.

## My calls, for the owner to change

- Same look as now, not a redesign.
- React stays for the interactive parts.
- The charts lose their pop-up box and gain small tooltips.
- The Vercel files are removed.

## What was built, where it differs from the text above

- The plain sections kept their present `.tsx` files instead of becoming `.astro` files. Astro writes them into the page when it is built and
  sends no scripts for them, so the result is the same and their tests did not have to change.
- First load is about 95 KB of compressed scripts, not counting the 3D engine. The whole page, scrolled to the end, is about 166 KB.
- The scale of the model-check chart now goes to 2.4 instead of 2.2. The old scale showed 0.55 as "0.6" and 1.65 as "1.6"; the new labels are exact.
- ESLint is gone, because its rules came from Next.js and GitHub never ran it. `astro check` checks the types before every test run.
