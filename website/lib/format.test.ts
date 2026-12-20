import { describe, expect, it } from "vitest";
import { interval, pct, points, signed, verdict } from "./format";
import { headline } from "./data";

describe("format", () => {
  it("formats percentages", () => {
    expect(pct(0.62406)).toBe("62.4%");
  });
  it("formats point differences with sign", () => {
    expect(points(0.0602)).toBe("+6.0 pts");
    expect(points(-0.015)).toBe("-1.5 pts");
  });
  it("formats signed numbers", () => {
    expect(signed(-0.35354)).toBe("-0.354");
  });
  it("formats intervals", () => {
    expect(
      interval({ mean: 0.06, low: -0.015, high: 0.143, established: false }, points),
    ).toBe("95% interval -1.5 pts to +14.3 pts");
  });
  it("gives a verdict", () => {
    expect(verdict({ mean: -0.35, low: -0.53, high: -0.18, established: true })).toBe("Established");
    expect(verdict({ mean: 0.06, low: -0.015, high: 0.143, established: false })).toBe("Not established");
  });
  it("imports data", () => {
    expect(headline.races).toBe(133);
  });
});

import { bandLabel } from "./format";

describe("bandLabel", () => {
  it("never shows a negative zero", () => {
    expect(bandLabel("-0.00-0.02")).toBe("0–2%");
  });
  it("formats ordinary bands", () => {
    expect(bandLabel("0.10-0.20")).toBe("10–20%");
    expect(bandLabel("0.02-0.05")).toBe("2–5%");
  });
  it("falls back to the raw label when it cannot parse", () => {
    expect(bandLabel("weird")).toBe("weird");
  });
});
