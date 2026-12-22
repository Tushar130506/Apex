import type { FieldTeam } from "./data";

/**
 * Laps each team has fallen behind the fastest after `laps` laps, from its
 * measured race pace alone (no pit stops, traffic or safety cars).
 */
export function lapsBehind(teams: FieldTeam[], laps: number): number[] {
  const best = Math.min(...teams.map((t) => t.gap_pct));
  return teams.map((t) => (laps * (t.gap_pct - best)) / 100);
}

/** The CSS custom property holding a team's colour, e.g. "--team-red-bull-racing". */
export function teamToken(team: string): string {
  return `--team-${team.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}`;
}
