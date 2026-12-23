import { describe, expect, it } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import TrackExplorer from "./TrackExplorer";
import { trackModels } from "@/lib/data";

const picker = () => screen.getByRole("group", { name: "Circuit" });

describe("TrackExplorer", () => {
  it("renders a button per track with aria-pressed", () => {
    render(<TrackExplorer />);
    const buttons = within(picker()).getAllByRole("button");
    expect(buttons.length).toBe(trackModels.tracks.length);
    expect(buttons[0].getAttribute("aria-pressed")).toBe("true");
    expect(buttons.slice(1).every((b) => b.getAttribute("aria-pressed") === "false")).toBe(true);
  });

  it("switching track updates the panel", () => {
    render(<TrackExplorer />);
    const spa = trackModels.tracks.find((t) => t.id === "spa")!;
    fireEvent.click(within(picker()).getByRole("button", { name: spa.name }));
    expect(within(picker()).getByRole("button", { name: spa.name }).getAttribute("aria-pressed")).toBe("true");
    const panel = screen.getByRole("region", { name: /Belgian Grand Prix · Spa-Francorchamps/ });
    expect(panel.textContent).toContain(`${(spa.length_m / 1000).toFixed(3)} km`);
    expect(panel.textContent).toContain(`${spa.elevation_m.toFixed(0)} m`);
    expect(panel.textContent).toContain(`${spa.corners.length}`);
    const podium = within(panel).getByRole("list", { name: "Real podium" });
    expect(within(podium).getAllByRole("listitem").map((li) => li.textContent?.replace(/^P\d/, ""))).toEqual(
      spa.forecast.podium,
    );
    const picks = within(panel).getByRole("list", { name: "APEX pre-race picks" });
    expect(picks.textContent).toContain(spa.forecast.picks[0].driver);
    expect(picks.textContent).toContain(`${(spa.forecast.picks[0].win * 100).toFixed(0)}%`);
  });

  it("shows the race and circuit as OpenF1 names them", () => {
    render(<TrackExplorer />);
    const kl = trackModels.tracks.find((t) => t.race_id === "2026_16")!;
    fireEvent.click(within(picker()).getByRole("button", { name: kl.name }));
    expect(screen.getByRole("heading", { name: "Bahrain Grand Prix · Kuala Lumpur" })).toBeTruthy();
  });

  it("states height exaggeration and detected corners", () => {
    render(<TrackExplorer />);
    const section = document.getElementById("tracks")!;
    expect(section.textContent).toContain(`height x${trackModels.height_exaggeration}`);
    expect(section.textContent).toContain("detected from braking points, not official numbering");
    expect(section.textContent).toContain("Shapes and heights: OpenF1 car positions, one race lap.");
  });

  it("says which race is missing and why", () => {
    render(<TrackExplorer />);
    expect(trackModels.skipped.map((s) => s.race_id)).toEqual(["2026_6"]);
    expect(screen.getByText(/Monaco is missing: OpenF1 has no position data for it/)).toBeTruthy();
    expect(screen.getByText(new RegExp(`${trackModels.tracks.length} of 23 rounds`))).toBeTruthy();
  });
});
