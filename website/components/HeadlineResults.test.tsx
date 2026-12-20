import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import HeadlineResults from "./HeadlineResults";

describe("HeadlineResults", () => {
  it("shows the headline figures from the exported data", () => {
    render(<HeadlineResults />);
    for (const text of ["62.4%", "56.4%", "1.130", "1.483", "91.7%", "+6.0 pts", "82.9%"]) {
      expect(screen.getAllByText(text, { exact: false }).length).toBeGreaterThan(0);
    }
  });

  it("gives each comparison its interval and an honest verdict", () => {
    render(<HeadlineResults />);
    const logLoss = screen.getByRole("article", { name: /log loss/i });
    expect(within(logLoss).getByText("Established")).toBeTruthy();
    expect(within(logLoss).getByText(/95% interval -0\.529 to -0\.183/)).toBeTruthy();

    const winner = screen.getByRole("article", { name: /winner accuracy/i });
    expect(within(winner).getByText("Not established")).toBeTruthy();
    expect(within(winner).getByText(/95% interval -1\.5 pts to \+14\.3 pts/)).toBeTruthy();
  });

  it("closes with the pole-sitter caveat", () => {
    render(<HeadlineResults />);
    expect(
      screen.getByText(/The pole-sitter wins more than half of F1 races/),
    ).toBeTruthy();
  });
});
