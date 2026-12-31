import { JSDOM } from "jsdom";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { calibration, fit, headline, raceForecast, season } from "@/lib/data";
import { trackModels } from "@/lib/circuits";
import { pct } from "@/lib/format";
import { results } from "@/lib/results";
import { NAV_ITEMS } from "@/components/Nav";
import { checkLive } from "../scripts/check-live.js";
import { currentVersion, notReady } from "../scripts/deploy.js";
import { built, serve, settings } from "../scripts/site.js";

const files = join(built, "assets");
const html = readFileSync(join(files, "index.html"), "utf8");
// No scripts run here, so this is the page as a visitor without JavaScript gets it.
const page = new JSDOM(html).window.document;
const text = (id: string) => page.getElementById(id)!.textContent!;
const rows = (id: string, n = 0) => page.getElementById(id)!.querySelectorAll("table")[n].querySelectorAll("tbody tr").length;

describe("the page without JavaScript", () => {
  it("has every section its menu links to, in order", () => {
    expect([...page.querySelectorAll("main section[id]")].map((s) => s.id)).toEqual(NAV_ITEMS.map((n) => n.id));
  });

  it("shows the figures and every table row from data/", () => {
    expect(text("results")).toContain(pct(headline.winner_accuracy.model));
    expect(rows("races")).toBe(results.seasons.at(-1)!.races);
    expect([rows("calibration"), rows("calibration", 1)]).toEqual([calibration.win.length, calibration.podium.length]);
    expect(rows("example")).toBe(raceForecast.drivers.length);
    expect(text("championship")).toContain(String(season.season));
    expect(rows("checks")).toBe(fit.variants.length);
    for (const t of trackModels.tracks) expect(text("tracks")).toContain(t.name);
  });

  it("shows the opening circuit as a drawing until the 3D starts", () => {
    expect(page.querySelectorAll("#top figure svg path").length).toBeGreaterThan(3);
  });
});

describe("the charts", () => {
  const near = (value: string | null, fraction: number) => expect(parseFloat(value!) / 100).toBeCloseTo(fraction, 4);

  it("puts every calibration point where its numbers say", () => {
    for (const [name, bins] of [["Win", calibration.win], ["Podium", calibration.podium]] as const) {
      const dots = page.querySelectorAll(`#calibration [data-series=${name}] circle`);
      expect(dots.length).toBe(bins.length);
      bins.forEach((b, i) => {
        near(dots[i].getAttribute("cx"), b.predicted);
        near(dots[i].getAttribute("cy"), 1 - b.observed);
        expect(dots[i].textContent).toContain(`${b.rows} forecasts`);
      });
    }
  });

  it("draws two bars per variant to one scale, inside the frame", () => {
    const groups = [...page.querySelectorAll("#checks [data-bar]")];
    expect(groups.length).toBe(fit.variants.length);
    const scale = parseFloat(groups[0].querySelector("rect")!.getAttribute("height")!) / fit.variants[0].in_sample;
    groups.forEach((g, i) => {
      const heights = [...g.querySelectorAll("rect")].map((r) => parseFloat(r.getAttribute("height")!));
      expect(heights[0]).toBeCloseTo(fit.variants[i].in_sample * scale, 1);
      expect(heights[1]).toBeCloseTo(fit.variants[i].out_of_sample * scale, 1);
      expect(Math.max(...heights)).toBeLessThanOrEqual(100);
    });
  });
});

describe("what a visitor downloads", () => {
  it("is at most 200 KB of compressed scripts, not counting the 3D engine", () => {
    const all = readdirSync(join(files, "_astro")).filter((f) => f.endsWith(".js"));
    const engine = all.filter((f) => /^three\.|^RoomEnvironment/.test(f));
    expect(engine.length).toBeGreaterThan(0);
    const size = all.filter((f) => !engine.includes(f)).reduce((sum, f) => sum + gzipSync(readFileSync(join(files, "_astro", f))).length, 0);
    console.log(`Scripts without the 3D engine: ${Math.round(size / 1024)} KB compressed`);
    expect(size).toBeLessThan(200 * 1024);
  });

  it("contains only the site, not its source, settings or notes", () => {
    const names = readdirSync(files).sort();
    expect(names).toEqual(["404.html", "_astro", "_headers", "favicon.ico", "index.html", "robots.txt"]);
    expect(readdirSync(join(files, "_astro")).filter((f) => !/\.(js|css|woff2)$/.test(f))).toEqual([]);
  });

  it("loads nothing from another website", () => {
    const loaded = [...page.querySelectorAll("[src], link[href]:not([rel=canonical])")].map((e) => e.getAttribute("src") ?? e.getAttribute("href")!);
    expect(loaded.filter((u) => /^(https?:)?\/\//.test(u))).toEqual([]);
  });
});

describe("as Cloudflare serves it", () => {
  let site: Awaited<ReturnType<typeof serve>>;
  beforeAll(async () => { site = await serve(); });
  afterAll(() => site.close());

  it("passes the check used on the live site", async () => {
    expect(await checkLive(site.url)).toEqual([]);
  });

  it("allows only its own scripts, by fingerprint", async () => {
    const answer = await fetch(site.url);
    const policy = answer.headers.get("content-security-policy")!;
    const scripts = policy.match(/script-src ([^;]*)/)![1];
    expect(scripts).not.toContain("unsafe");
    const inline = [...html.matchAll(/<script\b(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
    expect(inline.length).toBeGreaterThan(0);
    for (const code of inline) expect(scripts).toContain(`'sha256-${createHash("sha256").update(code).digest("base64")}'`);
    expect(policy).toContain("frame-ancestors 'none'");
    expect(answer.headers.get("x-content-type-options")).toBe("nosniff");
    expect(answer.headers.get("strict-transport-security")).toContain("max-age=31536000");
  });

  it("does not serve the site's own files", async () => {
    for (const path of ["/_headers", "/package.json", "/site.config.json", "/data/headline.json", "/.git/config"]) {
      expect((await fetch(site.url + path)).status, path).toBe(404);
    }
  });
});

describe("publishing", () => {
  it('gives the site an address only while "online" is true', () => {
    const worker = JSON.parse(readFileSync(join(built, "worker.config.json"), "utf8"));
    const { online, siteUrl } = settings();
    expect(worker.workersDev).toBe(online);
    expect(worker.previewUrls).toBe(false);
    expect(worker.domains ?? []).toEqual([]);
    expect(new URL(siteUrl).hostname.split(".")[0]).toBe(worker.name);
    expect(page.querySelector("link[rel=canonical]")!.getAttribute("href")).toBe(`${siteUrl}/`);
  });

  it("refuses to publish while the site is meant to be private", () => {
    expect(notReady({ online: false, offline: false })).toMatch(/stays private/);
    expect(notReady({ online: true, offline: true })).toMatch(/"online" to false/);
    expect(notReady({ online: true, offline: false })).toBeNull();
    expect(notReady({ online: false, offline: true })).toBeNull();
  });

  it("goes back to the version with the most visitors in the newest deployment", () => {
    const list = [{ versions: [{ version_id: "a", percentage: 10 }, { version_id: "b", percentage: 90 }] }, { versions: [{ version_id: "c", percentage: 100 }] }];
    for (const shape of [{ deployments: list }, { result: { deployments: list } }, list]) expect(currentVersion(JSON.stringify(shape))).toBe("b");
    for (const odd of ["", "{}", "[]", "null", "Error"]) expect(currentVersion(odd)).toBeNull();
  });
});
