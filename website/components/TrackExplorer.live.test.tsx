import { describe, expect, it, vi } from "vitest";
import { useEffect } from "react";
import { render, waitFor } from "@testing-library/react";
import { trackModels } from "@/lib/circuits";

// Stand-in for the WebGL scene: reports itself live once mounted, as the real one does after its first frame.
vi.mock("./three/TrackModelScene", () => ({
  default: function LiveScene({ onLive }: { onLive?: (live: boolean) => void }) {
    useEffect(() => {
      onLive?.(true);
      return () => onLive?.(false);
    }, [onLive]);
    return <div data-live />;
  },
}));

import TrackExplorer from "./TrackExplorer";

describe("TrackExplorer with a live 3D scene", () => {
  it("captions the 3D model: exaggeration, pins and how to turn and zoom", async () => {
    render(<TrackExplorer />);
    const caption = () => document.querySelector("#tracks figcaption")!.textContent ?? "";
    await waitFor(() => expect(caption()).toContain("Drag to turn, pinch or Ctrl+scroll to zoom."));
    expect(caption()).toContain(`height x${trackModels.height_exaggeration}`);
    expect(caption()).toContain("White bar: start/finish.");
    expect(caption()).toContain("detected from the slowest points of the lap, not official numbering");
    expect(caption()).not.toContain("Flat plan view");
  });
});
