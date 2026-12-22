import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import HeadlineResults from "./HeadlineResults";

describe("HeadlineResults", () => {
  it("shows each headline figure inside its own card", () => {
    render(<HeadlineResults />);
    const cards: [RegExp, string[]][] = [
      [/winner log loss/i, ["1.124", "1.484"]],
      [/winner accuracy/i, ["62.0%", "56.2%", "+5.8 pts"]],
      [/top three/i, ["92.0%"]],
      [/championship favourite/i, ["82.9%"]],
    ];
    for (const [name, figures] of cards) {
      const card = screen.getByRole("article", { name });
      for (const figure of figures) expect(card.textContent).toContain(figure);
    }
  });

  it("says three seasons is a small sample", () => {
    render(<HeadlineResults />);
    expect(
      screen.getByText(/3 seasons is a small sample, and one had a dominant champion/),
    ).toBeTruthy();
  });

  it("gives each comparison its interval and an honest verdict", () => {
    render(<HeadlineResults />);
    const logLoss = screen.getByRole("article", { name: /log loss/i });
    expect(within(logLoss).getByText("Established")).toBeTruthy();
    expect(within(logLoss).getByText(/95% interval -0\.544 to -0\.194/)).toBeTruthy();

    const winner = screen.getByRole("article", { name: /winner accuracy/i });
    expect(within(winner).getByText("Not established")).toBeTruthy();
    expect(within(winner).getByText(/95% interval -2\.2 pts to \+13\.9 pts/)).toBeTruthy();
  });

  it("closes with the pole-sitter caveat", () => {
    render(<HeadlineResults />);
    expect(
      screen.getByText(/The pole-sitter wins more than half of F1 races/),
    ).toBeTruthy();
  });
});
