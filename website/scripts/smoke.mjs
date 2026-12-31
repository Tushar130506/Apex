// Local phone/desktop check of the built site. Run after `npm run build`.
// Usage: node scripts/smoke.mjs [screenshot-dir]  (or SMOKE_OUT=dir)
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

// The winner-accuracy figure the page must show, as the site formats it (0.62044 -> "62.0%").
const headline = JSON.parse(fs.readFileSync(path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../data/headline.json"), "utf8"));
const accuracy = `${(headline.winner_accuracy.model * 100).toFixed(1)}%`;
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../.cloudflare/output/v1/workers/default/assets");
const outDir = path.resolve(process.argv[2] || process.env.SMOKE_OUT || fileURLToPath(new URL("../.smoke", import.meta.url)));
fs.mkdirSync(outDir, { recursive: true });

const types = {
  ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain",
  ".woff2": "font/woff2", ".map": "application/json",
};
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (p.endsWith("/")) p += "index.html";
  const file = path.join(root, p);
  if (!(file === root || file.startsWith(root + path.sep)) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404).end("not found");
    return;
  }
  res.writeHead(200, { "content-type": types[path.extname(file)] || "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const url = `http://127.0.0.1:${server.address().port}/`;

const ids = ["results", "races", "calibration", "example", "championship", "laps", "tracks", "strategy", "checks", "how", "limits"];
const failures = [];
const browser = await chromium.launch();

for (const [name, width, height] of [["375", 375, 812], ["1280", 1280, 800]]) {
  const page = await browser.newPage({ viewport: { width, height } });
  const errors = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(url, { waitUntil: "networkidle" });

  const r = await page.evaluate(([ids, accuracy]) => {
    const iw = window.innerWidth;
    const clipped = (el) => {
      for (let a = el.parentElement; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
        if (["auto", "scroll", "hidden"].includes(getComputedStyle(a).overflowX)) return true;
      }
      return false;
    };
    const offenders = [];
    for (const el of document.body.querySelectorAll("*")) {
      const b = el.getBoundingClientRect();
      if (b.width === 0 && b.height === 0) continue;
      if (b.right > iw + 1 && !clipped(el)) {
        offenders.push(`${el.tagName.toLowerCase()}${el.className ? "." + String(el.className.baseVal ?? el.className).split(" ")[0] : ""} right=${Math.round(b.right)}`);
      }
    }
    return {
      scrollWidth: document.documentElement.scrollWidth,
      iw,
      offenders: offenders.slice(0, 10),
      missing: ids.filter((id) => !document.getElementById(id)),
      hasAccuracy: document.body.innerText.includes(accuracy),
    };
  }, [ids, accuracy]);

  if (r.scrollWidth > r.iw) failures.push(`${name}: scrollWidth ${r.scrollWidth} > ${r.iw}`);
  if (r.offenders.length) failures.push(`${name}: elements past right edge: ${r.offenders.join("; ")}`);
  if (r.missing.length) failures.push(`${name}: missing sections ${r.missing.join(", ")}`);
  if (!r.hasAccuracy) failures.push(`${name}: "${accuracy}" not found`);
  if (errors.length) failures.push(`${name}: console errors: ${errors.join(" | ")}`);
  if (!(await page.getByText(accuracy).first().isVisible())) failures.push(`${name}: "${accuracy}" not visible`);

  await page.screenshot({ path: path.join(outDir, `smoke-${name}.png`), fullPage: true });
  await page.close();
}

await browser.close();
server.close();
if (failures.length) {
  console.error("smoke FAILED\n" + failures.join("\n"));
  process.exit(1);
}
console.log("smoke ok");
