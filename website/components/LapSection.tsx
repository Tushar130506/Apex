"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import Section from "./Section";
import { TRACK_IDS, tracks, type TrackId } from "@/lib/data";
import { teamToken } from "@/lib/field";
import { wearAt, wearPath } from "@/lib/wear";
import { TrackOutline } from "./three/LapScene";

const TyreScene = dynamic(() => import("./three/TyreScene"), { ssr: false });

const LapScene = dynamic(() => import("./three/LapScene"), {
  ssr: false,
  loading: () => null,
});

const SHORT: Record<TrackId, string> = {
  losail: "Losail",
  bahrain: "Bahrain",
  suzuka: "Suzuka",
  monza: "Monza",
  silverstone: "Silverstone",
};

const AXES = { x0: 34, x1: 300, y0: 132, y1: 10, maxSeconds: 3.5, laps: 30 };

/** The team's colour token, grey if a team is missing from globals.css. */
function teamColour(team: string) {
  return `var(${teamToken(team)}, var(--haze))`;
}

export default function LapSection() {
  const [id, setId] = useState<TrackId>("losail");
  const [lap, setLap] = useState(1);
  const [picked, setPicked] = useState<number | null>(null);
  const track = tracks[id];
  const teams = track.field.teams;
  const wear = wearAt(track, lap);

  const choose = (next: TrackId) => {
    setId(next);
    setPicked(null);
    setLap(1);
  };

  return (
    <Section
      id="laps"
      title="Replay a stint on a real track"
      kicker="One dot per team, spreading out at the race pace APEX measured. The tyre curve is APEX's measured wear at this circuit."
    >
      <div className="flex flex-wrap gap-2" role="group" aria-label="Circuit">
        {TRACK_IDS.map((t) => (
          <button
            key={t}
            type="button"
            aria-pressed={t === id}
            onClick={() => choose(t)}
            className="rounded-[var(--radius-card)] border border-rule px-3.5 py-2 text-sm font-semibold text-ink transition-[color,background-color,border-color,transform] hover:border-muted active:translate-y-px focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent aria-pressed:border-ink aria-pressed:bg-paper-3"
          >
            {SHORT[t]}
          </button>
        ))}
      </div>

      <div className="mt-8 grid gap-8 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <figure className="m-0">
          <div className="relative aspect-[4/3] overflow-hidden rounded-[var(--radius-card)] stage">
            <TrackOutline track={track} />
            <LapScene key={id} track={track} onLap={setLap} selected={picked} />
          </div>
          <figcaption className="mt-3 text-sm text-muted">
            {track.name}, {track.length_km.toFixed(3)} km and {track.corners} corners. Gaps use each team&apos;s
            race pace in the {track.field.season} race here; no pit stops, traffic or safety cars. Drag to turn the view.
          </figcaption>
        </figure>

        <div className="flex min-w-0 flex-col gap-6">
          <div className="flex items-center gap-[var(--space-lg)]">
          <div className="stage relative aspect-square w-32 shrink-0 overflow-hidden rounded-[var(--radius-card)] sm:w-40">
            <TyreScene wear={wear} maxWear={AXES.maxSeconds} />
          </div>
          <dl className="m-0 flex gap-8" aria-live="polite">
            <div>
              <dt className="text-sm text-muted">Lap</dt>
              <dd className="figure m-0 text-5xl tabular-nums text-ink">{lap}</dd>
            </div>
            <div>
              <dt className="text-sm text-muted">Tyres, against new</dt>
              <dd className="figure m-0 text-5xl tabular-nums text-ink">
                +{wear.toFixed(2)} s
              </dd>
            </div>
          </dl>
          </div>

          <div>
            <h3 className="font-display text-lg font-semibold text-ink">Tyre wear over 30 laps</h3>
            <svg viewBox="0 0 310 150" className="mt-2 w-full" role="img"
              aria-label={`Seconds a lap lost to tyre wear at ${SHORT[id]}: ${track.deg20.toFixed(2)} s by lap 20.`}>
              {[0, 1, 2, 3].map((s) => {
                const y = AXES.y0 + ((AXES.y1 - AXES.y0) * s) / AXES.maxSeconds;
                return (
                  <g key={s}>
                    <line x1={AXES.x0} x2={AXES.x1} y1={y} y2={y} stroke="var(--kerb-line)" />
                    <text x={AXES.x0 - 6} y={y + 4} textAnchor="end" fontSize="10" fill="var(--haze)">{s} s</text>
                  </g>
                );
              })}
              <text x={AXES.x0} y="148" fontSize="10" fill="var(--haze)">lap 0</text>
              <text x={AXES.x1} y="148" fontSize="10" textAnchor="end" fill="var(--haze)">lap 30</text>
              {TRACK_IDS.filter((t) => t !== id).map((t) => (
                <path key={t} d={wearPath(tracks[t], AXES)} fill="none" stroke="var(--haze)" strokeOpacity="0.35" />
              ))}
              <path d={wearPath(track, AXES)} fill="none" stroke="var(--sodium)" strokeWidth="2.5" />
              <circle
                cx={AXES.x0 + ((AXES.x1 - AXES.x0) * lap) / AXES.laps}
                cy={AXES.y0 + ((AXES.y1 - AXES.y0) * Math.min(wear, AXES.maxSeconds)) / AXES.maxSeconds}
                r="4.5"
                fill="var(--sodium)"
              />
            </svg>
            <p className="mt-1 text-sm text-muted">
              The tyre beside the lap count thins and greys with this loss, as a picture of it. Grey lines: the other four circuits. {track.deg20.toFixed(2)} s lost by lap 20 here, from {track.races} races
              (range {track.deg20_range} s).
            </p>
          </div>

          <div>
            <h3 className="font-display text-lg font-semibold text-ink">The field, fastest first</h3>
            <ul className="mt-2 grid grid-cols-1 gap-1 sm:grid-cols-2 lg:grid-cols-1">
              {teams.map((t, i) => (
                <li key={t.team}>
                  <button
                    type="button"
                    aria-pressed={picked === i}
                    onClick={() => setPicked(picked === i ? null : i)}
                    className="flex w-full items-center gap-2.5 rounded px-2 py-1.5 text-left text-sm text-ink transition-[color,background-color,transform] hover:bg-paper-2 active:translate-y-px focus-visible:outline-2 focus-visible:outline-accent aria-pressed:bg-paper-2"
                  >
                    <span aria-hidden="true" className="size-3 shrink-0 rounded-full" style={{ background: teamColour(t.team) }} />
                    <span className="min-w-0 flex-1 truncate">{t.team}</span>
                    <span className="tabular-nums text-muted">
                      {t.gap_pct <= 0 ? "" : "+"}{t.gap_pct.toFixed(2)}%
                    </span>
                  </button>
                </li>
              ))}
            </ul>
            <p className="mt-2 text-sm text-muted">
              Race pace against the median team, in % of a lap. Pick a team to find its dot.
            </p>
          </div>
        </div>
      </div>
      <p className="mt-8 max-w-3xl text-sm text-muted">
        Track outlines: f1-circuits by Tomislav Bacinger (MIT). Dots use approximate team colours; teams with similar colours are told apart by picking them in the list.
      </p>
    </Section>
  );
}
