/** Turning a track model (metres, OpenF1 frame) into scene and SVG coordinates. */
import type { TrackModel } from "./data";

export type ScenePoint = { x: number; y: number; z: number };

function frame(model: TrackModel, size: number) {
  const xs = model.points.map((p) => p[0]), ys = model.points.map((p) => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  return {
    cx: (minX + maxX) / 2,
    cy: (minY + maxY) / 2,
    s: size / Math.max(maxX - minX, maxY - minY),
  };
}

/**
 * Scene units: x east, z south (so north is away from the viewer, as in the
 * lap view), y up. The larger side of the plan is `size` units; heights use
 * the same scale times `exaggeration`.
 */
export function scenePoints(model: TrackModel, size: number, exaggeration: number): ScenePoint[] {
  const { cx, cy, s } = frame(model, size);
  return model.points.map(([x, y, z]) => ({ x: (x - cx) * s, y: z * s * exaggeration, z: -(y - cy) * s }));
}

/** Scene units per metre for a model drawn at `size`. */
export function sceneScale(model: TrackModel, size: number): number {
  return frame(model, size).s;
}

/** Closed SVG path of the plan view in a `box`-wide square centred on box/2, north up. */
export function outlinePath(model: TrackModel, box: number, size = box * 0.86): string {
  const pts = scenePoints(model, size, 0);
  return pts.map((p, i) => `${i ? "L" : "M"}${(p.x + box / 2).toFixed(1)} ${(p.z + box / 2).toFixed(1)}`).join("") + "Z";
}

/** Round number from a race id such as "2026_10". */
export function roundOf(raceId: string): number {
  return Number(raceId.split("_")[1]);
}

/** Sector colours from the site tokens: medium yellow, intermediate green, hard white (tyre compounds). */
export const SECTOR_TOKENS = ["--color-medium", "--color-inter", "--color-hard"] as const;
/** The same colours as literals (lib/palette.ts), for when the tokens cannot be read. */
export const SECTOR_FALLBACK = ["#edcc48", "#5bbd74", "#edebe2"];

export type OutlineMarks = {
  /** Start/finish tick across the road at the first point. */
  start: { x1: number; y1: number; x2: number; y2: number };
  /** Each detected corner: its point on the road and where its number goes, off the road and outward. */
  corners: { n: number; x: number; y: number; lx: number; ly: number }[];
};

/** Start/finish tick and corner positions for the SVG outline drawn by `outlinePath` in the same `box`. */
export function outlineMarks(model: TrackModel, box: number, size = box * 0.86): OutlineMarks {
  const pts = scenePoints(model, size, 0).map((p) => ({ x: p.x + box / 2, y: p.z + box / 2 }));
  const n = pts.length;
  const normal = (i: number) => {
    const a = pts[(i - 1 + n) % n], b = pts[(i + 1) % n];
    const tx = b.x - a.x, ty = b.y - a.y, len = Math.hypot(tx, ty) || 1;
    return { x: -ty / len, y: tx / len };
  };
  const p0 = pts[0], q0 = normal(0), half = box * 0.03;
  const start = { x1: p0.x + q0.x * half, y1: p0.y + q0.y * half, x2: p0.x - q0.x * half, y2: p0.y - q0.y * half };
  const off = box * 0.05, edge = box * 0.035;
  const clamp = (v: number) => Math.max(edge, Math.min(box - edge, v));
  const corners = model.corners.map(({ n: num, index }) => {
    const p = pts[index % n], q = normal(index % n);
    // the side of the road facing away from the middle of the plan: the outside of the turn, mostly
    const out = q.x * (p.x - box / 2) + q.y * (p.y - box / 2) >= 0 ? 1 : -1;
    return { n: num, x: p.x, y: p.y, lx: clamp(p.x + q.x * off * out), ly: clamp(p.y + q.y * off * out) };
  });
  return { start, corners };
}
