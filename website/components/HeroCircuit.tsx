import { useState } from "react";
import { clientOnly } from "@/lib/clientOnly";
import type { TrackModel } from "@/lib/data";
import TrackModelOutline from "./TrackModelOutline";

const HeroTrackScene = clientOnly(() => import("./three/HeroTrackScene"));

/** The turning circuit at the top of the page, with its pause button. */
export default function HeroCircuit({ track, exaggeration }: { track: TrackModel; exaggeration: number }) {
  const [turning, setTurning] = useState(true);
  return (
    <figure className="relative m-0">
      <div className="stage relative aspect-[4/3] w-full overflow-hidden rounded-[var(--radius-card)] lg:aspect-[7/6]">
        {/* before scripts run, and without WebGL, the plan view stands in */}
        <div className="absolute inset-0 flex items-center justify-center p-[var(--space-xl)]">
          <TrackModelOutline model={track} />
        </div>
        <HeroTrackScene model={track} exaggeration={exaggeration} turning={turning} />
        <button
          type="button"
          onClick={() => setTurning((t) => !t)}
          aria-pressed={!turning}
          className="absolute bottom-[var(--space-md)] right-[var(--space-md)] z-[2] min-h-11 rounded-[var(--radius-card)] border border-rule bg-paper px-[var(--space-md)] text-sm text-ink-2 transition-colors duration-[var(--dur-short)] hover:border-rule-strong hover:text-ink"
        >
          {turning ? "Pause turning" : "Resume turning"}
        </button>
      </div>
      <figcaption className="mt-[var(--space-sm)] text-sm text-muted">
        {track.name}, drawn from one race lap of OpenF1 positions. {Math.round(track.elevation_m)} m of climb, shown
        {" "}{exaggeration} times taller. Drag to turn it.
      </figcaption>
    </figure>
  );
}
