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
