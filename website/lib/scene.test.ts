import { describe, expect, it } from "vitest";
import { flowVelocity } from "./flow";
import { wearAt, wearPath } from "./wear";
import { lapTimeline, normaliseOutline, positionAt } from "./trackMotion";
import { tracks } from "./tracks";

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

import * as THREE from "three";
import { vi } from "vitest";
import { trackModels } from "./circuits";
import { outlineMarks, outlinePath, scenePoints } from "./trackModel";
import { buildTrackScene, frameCamera, SIZE } from "@/components/three/TrackModelScene";

describe("track models", () => {
  const spa = trackModels.tracks.find((t) => t.id === "spa")!;
  const size = 12;
  const pts = scenePoints(spa, size, trackModels.height_exaggeration);

  it("centres the plan view and scales its larger side to the requested size", () => {
    const xs = pts.map((p) => p.x), zs = pts.map((p) => p.z);
    expect(Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs))).toBeCloseTo(size, 6);
    expect((Math.max(...xs) + Math.min(...xs)) / 2).toBeCloseTo(0, 6);
    expect((Math.max(...zs) + Math.min(...zs)) / 2).toBeCloseTo(0, 6);
  });

  it("puts north away from the viewer, as the lap view's outlines do (z = -y)", () => {
    const north = spa.points.reduce((a, b, i) => (b[1] > spa.points[a][1] ? i : a), 0);
    expect(Math.min(...pts.map((p) => p.z))).toBeCloseTo(pts[north].z, 9);
  });

  it("lifts heights by the stated factor on the same scale as the plan", () => {
    const xs = spa.points.map((p) => p[0]), ys = spa.points.map((p) => p[1]);
    const s = size / Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
    const top = Math.max(...spa.points.map((p) => p[2]));
    expect(Math.min(...pts.map((p) => p.y))).toBeCloseTo(0, 9);
    expect(Math.max(...pts.map((p) => p.y))).toBeCloseTo(top * s * 3, 6);
  });

  it("draws a closed SVG outline with north up", () => {
    const d = outlinePath(spa, 100);
    expect(d.startsWith("M")).toBe(true);
    expect(d.endsWith("Z")).toBe(true);
    expect((d.match(/L/g) ?? []).length).toBe(spa.points.length - 1);
  });

  it("dispose() releases every geometry, material and texture it made", () => {
    const made: THREE.Texture[] = [];
    const built = buildTrackScene(THREE, spa, {
      exaggeration: trackModels.height_exaggeration,
      makeLabel: () => { const t = new THREE.Texture(); made.push(t); return t; },
    });
    const geos = new Set<THREE.BufferGeometry>(), mats = new Set<THREE.Material>();
    built.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.geometry) geos.add(m.geometry);
      if (m.material) (Array.isArray(m.material) ? m.material : [m.material]).forEach((x) => mats.add(x));
    });
    expect(geos.size).toBeGreaterThan(3);
    expect(made.length).toBe(spa.corners.length);
    const spies = [...geos, ...mats, ...made].map((x) => vi.spyOn(x, "dispose"));
    built.dispose();
    for (const s of spies) expect(s).toHaveBeenCalled();
  });

  it("marks start/finish and every corner on the flat outline", () => {
    const box = 120;
    const marks = outlineMarks(spa, box);
    const [x0, y0] = outlinePath(spa, box).slice(1).split("L")[0].split(" ").map(Number);
    // the tick crosses the road at the first point
    expect((marks.start.x1 + marks.start.x2) / 2).toBeCloseTo(x0, 0);
    expect((marks.start.y1 + marks.start.y2) / 2).toBeCloseTo(y0, 0);
    expect(Math.hypot(marks.start.x2 - marks.start.x1, marks.start.y2 - marks.start.y1)).toBeGreaterThan(3);
    expect(marks.corners.map((c) => c.n)).toEqual(spa.corners.map((c) => c.n));
    for (const c of marks.corners) {
      // the number sits off the road, clear of its dot, and inside the box
      expect(Math.hypot(c.lx - c.x, c.ly - c.y)).toBeGreaterThan(3);
      for (const v of [c.lx, c.ly]) expect(v > 0 && v < box).toBe(true);
    }
  });

  const build = (model = spa) =>
    buildTrackScene(THREE, model, { exaggeration: trackModels.height_exaggeration, makeLabel: () => new THREE.Texture() });

  it("keeps corner badges a fixed size on screen, however far away", () => {
    const built = build();
    expect(built.labels.length).toBe(spa.corners.length);
    for (const l of built.labels) expect((l.material as THREE.SpriteMaterial).sizeAttenuation).toBe(false);
  });

  it("lifts a badge that sits by the start/finish bar higher on its stem", () => {
    const built = build();
    const road = scenePoints(spa, SIZE, trackModels.height_exaggeration);
    const lift = spa.corners.map((c, i) => built.labels[i].position.y - road[c.index].y);
    const near = spa.corners.map((c) => Math.hypot(road[c.index].x - road[0].x, road[c.index].z - road[0].z) < 1.4);
    expect(near.some(Boolean)).toBe(true); // Spa's last corner is by the line
    const low = Math.max(...lift.filter((_, i) => !near[i]));
    for (const [i, n] of near.entries()) if (n) expect(lift[i]).toBeGreaterThan(low + 0.3);
  });

  it("frames the model centred and in view at any turn, filling it from the opening angle", () => {
    const built = build();
    const camera = built.camera;
    camera.aspect = 4 / 3;
    const road = scenePoints(spa, SIZE, trackModels.height_exaggeration);
    const extent = (yaw: number) => {
      frameCamera(THREE, camera, built, { yaw, pitch: 0.62, zoom: 1 });
      const ndc = road.map((p) => new THREE.Vector3(p.x, p.y, p.z).project(camera));
      return { xs: ndc.map((v) => v.x), ys: ndc.map((v) => v.y) };
    };
    for (let yaw = 0; yaw < 6.3; yaw += 0.5) {
      const { xs, ys } = extent(yaw);
      for (const v of [...xs, ...ys]) expect(Math.abs(v)).toBeLessThan(0.95);
    }
    // the opening view (yaw 0.35): no big empty band above or below the track
    const { ys } = extent(0.35);
    expect(Math.max(...ys)).toBeGreaterThan(0.5);
    expect(Math.min(...ys)).toBeLessThan(-0.5);
  });
});
