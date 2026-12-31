import { describe, expect, it } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import TrackExplorer from "./TrackExplorer";
import { trackModels } from "@/lib/circuits";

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
    const panel = screen.getByRole("region", { name: /Belgian Grand Prix, Spa-Francorchamps/ });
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
    expect(screen.getByRole("heading", { name: "Bahrain Grand Prix, Kuala Lumpur" })).toBeTruthy();
  });

  it("without a live 3D scene, the caption describes the flat outline", () => {
    render(<TrackExplorer />);
    const caption = document.querySelector("#tracks figcaption")!;
    expect(caption.textContent).toContain("Flat plan view, north up.");
    expect(caption.textContent).toContain("detected from the slowest points of the lap, not official numbering");
    expect(caption.textContent).not.toMatch(/Drag|zoom|height x/);
    expect(document.getElementById("tracks")!.textContent).toContain("Shapes and heights: OpenF1 car positions, one race lap.");
  });

  it("draws start/finish and numbered corners on the flat outline", () => {
    render(<TrackExplorer />);
    const svg = document.querySelector("#tracks figure svg")!;
    const first = trackModels.tracks[0];
    expect(svg.querySelector("[data-mark=start]")).toBeTruthy();
    expect(svg.querySelectorAll("[data-mark=corner]").length).toBe(first.corners.length);
    expect([...svg.querySelectorAll("text")].map((t) => t.textContent)).toEqual(first.corners.map((c) => String(c.n)));
  });

  it("notes where round 16 was really held", () => {
    render(<TrackExplorer />);
    expect(screen.queryByText("Held at Sepang, Malaysia")).toBeNull();
    const kl = trackModels.tracks.find((t) => t.race_id === "2026_16")!;
    fireEvent.click(within(picker()).getByRole("button", { name: kl.name }));
    expect(screen.getByText("Held at Sepang, Malaysia")).toBeTruthy();
  });

  it("says which race is missing and why", () => {
    render(<TrackExplorer />);
    expect(trackModels.skipped.map((s) => s.race_id)).toEqual(["2026_6"]);
    expect(screen.getByText(/Monaco is missing: OpenF1 has no position data for it/)).toBeTruthy();
    expect(screen.getByText(new RegExp(`${trackModels.tracks.length} of 23 rounds`))).toBeTruthy();
  });
});
