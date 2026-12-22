import type { FieldTeam } from "./data";

/**
 * Laps each team has fallen behind the fastest after `laps` laps, from its
 * measured race pace alone (no pit stops, traffic or safety cars).
 */
export function lapsBehind(teams: FieldTeam[], laps: number): number[] {
  const best = Math.min(...teams.map((t) => t.gap_pct));
  return teams.map((t) => (laps * (t.gap_pct - best)) / 100);
}

/** Colour mix for a team by pace order: 0 for the fastest, 1 for the slowest. */
export function paceShade(index: number, count: number): number {
  return count > 1 ? index / (count - 1) : 0;
}
