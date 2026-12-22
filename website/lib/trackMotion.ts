/** Moving a car around a track outline: centring, scaling and corner-aware timing. */
export type Point = { x: number; z: number };
export type Timeline = { time: number[]; total: number };

/** Centre the outline on the origin and scale its larger side to `size` units. */
export function normaliseOutline(outline: [number, number][], size: number): Point[] {
  const xs = outline.map((p) => p[0]), zs = outline.map((p) => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minZ = Math.min(...zs), maxZ = Math.max(...zs);
  const cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2, s = size / Math.max(maxX - minX, maxZ - minZ);
  return outline.map(([x, z]) => ({ x: (x - cx) * s, z: (z - cz) * s }));
}

/**
 * Cumulative time to reach each point when speed drops where the line turns:
 * for show, not a lap simulation. time[n] is the whole lap.
 */
export function lapTimeline(pts: Point[], look = 3, smooth = 6): Timeline {
  const n = pts.length;
  const at = (i: number) => pts[((i % n) + n) % n];
  const raw = pts.map((_, i) => {
    const a = at(i - look), b = at(i), c = at(i + look);
    const t1 = Math.atan2(b.z - a.z, b.x - a.x), t2 = Math.atan2(c.z - b.z, c.x - b.x);
    let turn = Math.abs(t2 - t1);
    if (turn > Math.PI) turn = 2 * Math.PI - turn;
    return 0.3 + 0.7 * Math.exp(-turn * 4);
  });
  const speed = raw.map((_, i) => {
    let s = 0;
    for (let k = -smooth; k <= smooth; k++) s += raw[(((i + k) % n) + n) % n];
    return s / (2 * smooth + 1);
  });
  const time = [0];
  for (let i = 0; i < n; i++) {
    const a = pts[i], b = at(i + 1);
    time.push(time[i] + Math.hypot(b.x - a.x, b.z - a.z) / speed[i]);
  }
  return { time, total: time[n] };
}

/** Position and heading (radians, from +x towards +z) at lap fraction u in [0, 1). */
export function positionAt(pts: Point[], tl: Timeline, u: number): Point & { heading: number; index: number } {
  const n = pts.length, t = (((u % 1) + 1) % 1) * tl.total;
  let lo = 0, hi = n;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (tl.time[mid] <= t) lo = mid; else hi = mid;
  }
  const a = pts[lo], b = pts[(lo + 1) % n];
  const f = (t - tl.time[lo]) / (tl.time[lo + 1] - tl.time[lo] || 1);
  return { x: a.x + (b.x - a.x) * f, z: a.z + (b.z - a.z) * f, heading: Math.atan2(b.z - a.z, b.x - a.x), index: lo };
}
