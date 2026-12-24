"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import { headline, results, trackModels } from "@/lib/data";
import { DASHBOARD_URL, GITHUB_URL, REPORT_URL } from "@/lib/links";
import TrackModelOutline from "./TrackModelOutline";

const HeroTrackScene = dynamic(() => import("./three/HeroTrackScene"), { ssr: false });

/** The hero circuit: Spa, the most elevation on the calendar. */
const HERO_TRACK = trackModels.tracks.find((t) => t.id === "spa") ?? trackModels.tracks[0];

export default function Hero() {
  const [turning, setTurning] = useState(true);
  const picked = results.races.filter((r) => r.correct).length;
  const track = HERO_TRACK;
  return (
    <header id="top" className="relative">
      <div className="container grid min-h-[calc(100svh-4rem)] items-center gap-[var(--space-xl)] py-[var(--space-2xl)] lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="relative z-[1] max-w-xl">
          <h1 className="max-w-[14ch] text-[length:var(--text-hero)] leading-[1.02] text-ink">
            The winner, called before lights out.
          </h1>
          <p className="mt-[var(--space-lg)] max-w-[40ch] text-[length:var(--text-lead)] leading-relaxed text-ink-2">
            APEX picked {picked} of {headline.races} Grand Prix winners, each from earlier races only.
          </p>
          <div className="mt-[var(--space-xl)] flex flex-wrap items-center gap-x-[var(--space-lg)] gap-y-[var(--space-sm)]">
            <a
              href={GITHUB_URL}
              className="inline-flex min-h-12 items-center rounded-[var(--radius-card)] bg-accent px-[var(--space-lg)] text-base font-semibold text-accent-ink transition-[background-color,transform] duration-[var(--dur-short)] ease-[var(--ease-out)] hover:bg-focus active:translate-y-px"
            >
              View the code on GitHub
            </a>
            <a
              href={REPORT_URL}
              className="inline-flex min-h-12 items-center text-base font-semibold text-ink underline decoration-rule-strong underline-offset-[0.3em] transition-colors duration-[var(--dur-short)] hover:decoration-ink"
            >
              Read the full report
            </a>
            {DASHBOARD_URL ? (
              <a href={DASHBOARD_URL} className="inline-flex min-h-12 items-center text-base font-semibold text-ink underline decoration-rule-strong underline-offset-[0.3em]">
                Open the live dashboard
              </a>
            ) : null}
          </div>
        </div>

        <figure className="relative m-0">
          <div className="stage relative aspect-[4/3] w-full overflow-hidden rounded-[var(--radius-card)] lg:aspect-[7/6]">
            {/* before scripts run, and without WebGL, the plan view stands in */}
            <div className="absolute inset-0 flex items-center justify-center p-[var(--space-xl)]">
              <TrackModelOutline model={track} />
            </div>
            <HeroTrackScene model={track} exaggeration={trackModels.height_exaggeration} turning={turning} />
            <button
              type="button"
              onClick={() => setTurning((t) => !t)}
              aria-pressed={!turning}
              className="absolute bottom-[var(--space-md)] right-[var(--space-md)] z-[2] min-h-11 rounded-[var(--radius-card)] border border-rule bg-paper/80 px-[var(--space-md)] text-sm text-ink-2 backdrop-blur transition-colors duration-[var(--dur-short)] hover:border-rule-strong hover:text-ink"
            >
              {turning ? "Pause turning" : "Resume turning"}
            </button>
          </div>
          <figcaption className="mt-[var(--space-sm)] text-sm text-muted">
            {track.name}, drawn from one race lap of OpenF1 positions. {Math.round(track.elevation_m)} m of climb, shown
            {" "}{trackModels.height_exaggeration} times taller. Drag to turn it.
          </figcaption>
        </figure>
      </div>
    </header>
  );
}
