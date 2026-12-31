import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import Hero from "./Hero";
import CarStage from "./CarStage";
import RaceResultsSection from "./RaceResultsSection";
import { headline } from "@/lib/data";
import { results } from "@/lib/results";
import { GITHUB_URL, REPORT_URL } from "@/lib/links";

describe("Hero", () => {
  it("states the picked winners from the results data", () => {
    render(<Hero />);
    const picked = results.races.filter((r) => r.correct).length;
    expect(screen.getByRole("heading", { level: 1, name: "The winner, called before lights out." })).toBeTruthy();
    expect(screen.getByText(`APEX picked ${picked} of ${headline.races} Grand Prix winners, each from earlier races only.`)).toBeTruthy();
    expect(picked).toBe(85);
  });

  it("keeps the code and report links", () => {
    render(<Hero />);
    expect(screen.getByRole("link", { name: "View the code on GitHub" }).getAttribute("href")).toBe(GITHUB_URL);
    expect(screen.getByRole("link", { name: "Read the full report" }).getAttribute("href")).toBe(REPORT_URL);
  });

  it("lets the visitor stop the turning circuit", () => {
    render(<Hero />);
    const button = screen.getByRole("button", { name: "Pause turning" });
    fireEvent.click(button);
    expect(screen.getByRole("button", { name: "Resume turning" }).getAttribute("aria-pressed")).toBe("true");
  });
});

describe("CarStage", () => {
  it("switches the compound, one pressed at a time", () => {
    render(<CarStage />);
    const soft = screen.getByRole("button", { name: "Soft" });
    expect(screen.getByRole("button", { name: "Medium" }).getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(soft);
    expect(soft.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: "Medium" }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByText(/wears quickest/)).toBeTruthy();
  });
});

describe("RaceResultsSection 3D chart", () => {
  it("explains how to read the columns", () => {
    render(<RaceResultsSection />);
    expect(screen.getByText(/Height is the chance APEX gave the eventual winner; a red\s+cap means its top pick won/)).toBeTruthy();
  });
});
