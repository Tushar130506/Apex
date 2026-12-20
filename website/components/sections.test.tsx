import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import CalibrationSection from "./CalibrationSection";
import RaceForecastSection from "./RaceForecastSection";
import ChampionshipSection from "./ChampionshipSection";
import { calibration, season } from "@/lib/data";
import type { Season } from "@/lib/data";

describe("CalibrationSection", () => {
  it("has a table with one row per win bin and clean band labels", () => {
    render(<CalibrationSection />);
    const table = screen.getByRole("table", { name: /win calibration/i });
    const rows = within(table).getAllByRole("row");
    expect(rows.length).toBe(1 + calibration.win.length);
    expect(within(table).getByText("0–2%")).toBeTruthy();
    expect(table.textContent).not.toContain("-0.00");
  });
});

describe("RaceForecastSection", () => {
  it("labels the forecast as a past example with a full table", () => {
    render(<RaceForecastSection />);
    expect(screen.getByText(/Qatar Grand Prix/)).toBeTruthy();
    expect(screen.getByText(/not a current prediction/)).toBeTruthy();
    const table = screen.getByRole("table");
    expect(within(table).getByText("RUS")).toBeTruthy();
  });
});

describe("ChampionshipSection", () => {
  it("says the title is clinched and shows no title odds", () => {
    render(<ChampionshipSection />);
    expect(screen.getByText("ANT has clinched the 2026 title")).toBeTruthy();
    expect(screen.queryByText(/title odds/i)).toBeNull();
    expect(screen.getByRole("table").textContent).toMatch(/412/);
  });
  it("shows title odds when nobody has clinched", () => {
    const open: Season = {
      ...season,
      drivers: season.drivers.map((d) => ({
        ...d,
        title_status: "alive",
        win_probability: d.driver === "ANT" ? 0.6 : d.driver === "VER" ? 0.4 : 0,
      })),
    };
    render(<ChampionshipSection season={open} />);
    expect(screen.getByRole("heading", { name: /title odds/i })).toBeTruthy();
    expect(screen.queryByText(/has clinched/)).toBeNull();
  });
});
