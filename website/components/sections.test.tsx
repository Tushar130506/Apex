import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import CalibrationSection from "./CalibrationSection";
import RaceForecastSection from "./RaceForecastSection";
import ChampionshipSection from "./ChampionshipSection";
import StrategySection from "./StrategySection";
import ChecksSection from "./ChecksSection";
import HowItWorks from "./HowItWorks";
import Limitations from "./Limitations";
import { calibration, fit, season } from "@/lib/data";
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

describe("StrategySection", () => {
  it("shows the tuned simulator figures and both verdicts", () => {
    render(<StrategySection />);
    expect(screen.getByText("68.8%")).toBeTruthy();
    expect(screen.getByText("6.3")).toBeTruthy();
    const closer = screen.getByText(/first stop closer than last year/i).closest("li")!;
    expect(closer.textContent).toMatch(/Established/);
    expect(closer.textContent).not.toMatch(/Not established/);
    const count = screen.getByText(/stop count against always one stop/i).closest("li")!;
    expect(count.textContent).toMatch(/Not established/);
    expect(screen.getByText(/no better than always hard/)).toBeTruthy();
  });
  it("marks cells with no value as a dash", () => {
    render(<StrategySection />);
    const row = screen.getByRole("row", { name: /always one stop/i });
    expect(row.textContent).toContain("–");
  });
});

describe("ChecksSection", () => {
  it("has one table row per variant and flags the published one", () => {
    render(<ChecksSection />);
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row").length).toBe(1 + fit.variants.length);
    expect(within(table).getAllByText("Published").length).toBe(1);
    expect(screen.getByText(/No variant is measurably better/)).toBeTruthy();
  });
});

describe("HowItWorks", () => {
  it("lists the six steps", () => {
    render(<HowItWorks />);
    for (const s of ["Data", "Features", "Race model", "Calibration", "Season", "Strategy"]) {
      expect(screen.getByRole("heading", { name: s })).toBeTruthy();
    }
  });
});

describe("Limitations", () => {
  it("states the pole-sitter and one-car limits", () => {
    render(<Limitations />);
    expect(screen.getByText(/pole-sitter/)).toBeTruthy();
    expect(screen.getByText(/one car/)).toBeTruthy();
  });
});
