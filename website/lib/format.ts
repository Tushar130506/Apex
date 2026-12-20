import type { Interval } from "./data";

const sign = (n: number) => (n > 0 ? "+" : n < 0 ? "-" : "");

/** Fraction to percentage: 0.624 -> "62.4%". */
export function pct(x: number, digits = 1): string {
  return `${(x * 100).toFixed(digits)}%`;
}

/** Difference of two fractions, shown in percentage points: 0.06 -> "+6.0 pts". */
export function points(x: number, digits = 1): string {
  const v = Number((x * 100).toFixed(digits));
  return `${sign(v)}${Math.abs(v).toFixed(digits)} pts`;
}

/** Signed plain number: -0.35354 -> "-0.354". */
export function signed(x: number, digits = 3): string {
  const v = Number(x.toFixed(digits));
  return `${sign(v)}${Math.abs(v).toFixed(digits)}`;
}

export function interval(i: Interval, f: (x: number) => string): string {
  return `95% interval ${f(i.low)} to ${f(i.high)}`;
}

/** "Established" only when the 95% interval excludes zero. */
export function verdict(i: Interval): "Established" | "Not established" {
  return i.established ? "Established" : "Not established";
}
