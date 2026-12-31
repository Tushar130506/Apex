import { describe, expect, it } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import RaceResultsSection, { ordinal } from "./RaceResultsSection";
import { results } from "@/lib/results";

describe("ordinal", () => {
  it("handles teens and the usual suffixes", () => {
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22].map(ordinal)).toEqual([
      "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd",
    ]);
  });
});

describe("RaceResultsSection", () => {
  it("shows the latest season's races by default, one row each", () => {
    render(<RaceResultsSection />);
    const latest = results.seasons[results.seasons.length - 1];
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row")).toHaveLength(latest.races + 1);
    expect(screen.getByRole("button", { name: new RegExp(String(latest.season)) }).getAttribute("aria-pressed")).toBe("true");
    expect(within(table).getAllByText("Picked")).toHaveLength(latest.picked);
  });

  it("switches season", () => {
    render(<RaceResultsSection />);
    const first = results.seasons[0];
    fireEvent.click(screen.getByRole("button", { name: new RegExp(String(first.season)) }));
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row")).toHaveLength(first.races + 1);
    expect(within(table).getAllByText("Picked")).toHaveLength(first.picked);
    expect(screen.getByText(new RegExp(`pole-sitter won ${first.pole_won}\\.`))).toBeTruthy();
  });

  it("states the all-season totals that match the headline", () => {
    render(<RaceResultsSection />);
    const picked = results.races.filter((r) => r.correct).length;
    expect(screen.getByText(new RegExp(`top pick won ${picked} of them`))).toBeTruthy();
  });
});
