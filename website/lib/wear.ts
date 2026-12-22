import type { Track } from "./data";

/** Seconds a lap lost to tyre wear after `lap` laps on the same set (never below zero). */
export function wearAt(track: Pick<Track, "deg" | "quad">, lap: number): number {
  return Math.max(0, track.deg * lap + track.quad * lap * lap);
}

export type WearAxes = { x0: number; x1: number; y0: number; y1: number; maxSeconds: number; laps: number };

/** SVG path of the wear curve from lap 0 to `laps`, in chart coordinates. */
export function wearPath(track: Pick<Track, "deg" | "quad">, a: WearAxes): string {
  let d = "";
  for (let l = 0; l <= a.laps; l++) {
    const x = a.x0 + ((a.x1 - a.x0) * l) / a.laps;
    const y = a.y0 + ((a.y1 - a.y0) * Math.min(wearAt(track, l), a.maxSeconds)) / a.maxSeconds;
    d += `${l ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
  }
  return d;
}
