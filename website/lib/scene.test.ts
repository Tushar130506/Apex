import { describe, expect, it } from "vitest";
import { flowVelocity } from "./flow";
import { wearAt, wearPath } from "./wear";
import { lapTimeline, normaliseOutline, positionAt } from "./trackMotion";
import { tracks } from "./data";

describe("flowVelocity", () => {
  it("is the free stream far from the car", () => {
    const [vx, vy, vz] = flowVelocity(-60, 1, 0);
    expect(vx).toBeCloseTo(1, 2);
    expect(Math.abs(vy)).toBeLessThan(0.01);
    expect(Math.abs(vz)).toBeLessThan(0.01);
  });
  it("slows ahead of the nose and lifts air over it", () => {
    const [vx, vy] = flowVelocity(-2.6, 0.5, 0);
    expect(vx).toBeLessThan(1);
    expect(vy).toBeGreaterThan(0);
  });
  it("has no vertical flow at the ground", () => {
    expect(Math.abs(flowVelocity(-1, 0, 0.3)[1])).toBeLessThan(1e-9);
    expect(Math.abs(flowVelocity(0.5, 0, -0.8)[1])).toBeLessThan(1e-9);
  });
  it("is mirror-symmetric across the car's centre plane", () => {
    const a = flowVelocity(2.4, 0.9, 0.4), b = flowVelocity(2.4, 0.9, -0.4);
    expect(a[0]).toBeCloseTo(b[0], 9);
    expect(a[1]).toBeCloseTo(b[1], 9);
    expect(a[2]).toBeCloseTo(-b[2], 9);
  });
});

describe("wear", () => {
  const losail = tracks.losail;
  it("matches the exported loss by lap 20 within rounding", () => {
    expect(wearAt(losail, 20)).toBeCloseTo(losail.deg * 20 + losail.quad * 400, 9);
    expect(Math.abs(wearAt(losail, 20) - losail.deg20)).toBeLessThan(0.02);
  });
  it("is zero on new tyres and never negative", () => {
    expect(wearAt(losail, 0)).toBe(0);
    for (const t of Object.values(tracks)) for (let l = 0; l <= 30; l++) expect(wearAt(t, l)).toBeGreaterThanOrEqual(0);
  });
  it("draws a path of 31 points from lap 0", () => {
    const d = wearPath(losail, { x0: 40, x1: 370, y0: 190, y1: 20, maxSeconds: 3.5, laps: 30 });
    expect(d.startsWith("M40.0 190.0")).toBe(true);
    expect((d.match(/L/g) ?? []).length).toBe(30);
  });
});

describe("track motion", () => {
  const pts = normaliseOutline(tracks.monza.outline, 12);
  it("centres and scales the outline to the requested size", () => {
    const xs = pts.map((p) => p.x), zs = pts.map((p) => p.z);
    const w = Math.max(...xs) - Math.min(...xs), h = Math.max(...zs) - Math.min(...zs);
    expect(Math.max(w, h)).toBeCloseTo(12, 6);
    expect((Math.max(...xs) + Math.min(...xs)) / 2).toBeCloseTo(0, 6);
  });
  it("spends longer per metre in corners than on straights", () => {
    const tl = lapTimeline(pts);
    expect(tl.time.length).toBe(pts.length + 1);
    const per = tl.time.slice(1).map((t, i) => t - tl.time[i]);
    expect(Math.max(...per) / Math.min(...per)).toBeGreaterThan(1.5);
  });
  it("wraps around: u=0 and u=1 are the same place", () => {
    const tl = lapTimeline(pts);
    const a = positionAt(pts, tl, 0), b = positionAt(pts, tl, 0.999999);
    expect(Math.hypot(a.x - b.x, a.z - b.z)).toBeLessThan(0.2);
  });
});

import { lapsBehind, teamToken } from "./field";
import { readFileSync } from "node:fs";
import path from "node:path";

describe("field replay", () => {
  const teams = tracks.losail.field.teams;
  it("starts level and opens gaps in proportion to measured pace", () => {
    expect(lapsBehind(teams, 0).every((x) => x === 0)).toBe(true);
    const after = lapsBehind(teams, 50);
    expect(after[0]).toBe(0);
    const i = teams.length - 1;
    expect(after[i]).toBeCloseTo((50 * (teams[i].gap_pct - teams[0].gap_pct)) / 100, 9);
    for (let k = 1; k < after.length; k++) expect(after[k]).toBeGreaterThanOrEqual(after[k - 1]);
  });
  it("has a colour token for every team in the data", () => {
    const css = readFileSync(path.join(__dirname, "../app/globals.css"), "utf8");
    expect(teamToken("Red Bull Racing")).toBe("--team-red-bull-racing");
    for (const t of Object.values(tracks)) for (const team of t.field.teams) {
      expect(css, team.team).toMatch(new RegExp(`${teamToken(team.team)}:\\s*#[0-9a-f]{6};`));
    }
  });
});
