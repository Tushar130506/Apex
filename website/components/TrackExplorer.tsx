"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import Section from "./Section";
import { trackModels } from "@/lib/data";
import { teamToken } from "@/lib/field";
import { SECTOR_TOKENS, roundOf } from "@/lib/trackModel";
import TrackModelOutline from "./TrackModelOutline";

const TrackModelScene = dynamic(() => import("./three/TrackModelScene"), {
  ssr: false,
  loading: () => null,
});

/** Plain names for rounds the build had to skip (the JSON carries only race ids). */
const SKIPPED_NAMES: Record<string, string> = { "2026_6": "Monaco" };

/**
 * Where a race was really held, when its name says otherwise. Round 16 kept
 * the Bahrain name but ran at Sepang: OpenF1's meeting name is
 * "FORMULA 1 GULF AIR BAHRAIN GRAND PRIX IN MALAYSIA 2026".
 */
const HELD_AT: Record<string, string> = { "2026_16": "Held at Sepang, Malaysia" };

const CORNERS_NOTE = "corners detected from the slowest points of the lap, not official numbering.";

const { tracks, skipped, height_exaggeration: factor } = trackModels;
const rounds = tracks.length + skipped.length;

export default function TrackExplorer() {
  const [id, setId] = useState(tracks[0].id);
  const [live, setLive] = useState(false);
  const model = tracks.find((t) => t.id === id) ?? tracks[0];
  const { picks, podium } = model.forecast;
  const missing = skipped.map((s) => SKIPPED_NAMES[s.race_id] ?? `Round ${roundOf(s.race_id)}`);

  return (
    <Section
      id="tracks"
      title="Every 2026 circuit in 3D"
      kicker="Each circuit's shape and height from a real race lap, with APEX's pre-race picks beside the podium that followed."
    >
      <div className="flex flex-wrap gap-1.5" role="group" aria-label="Circuit">
        {tracks.map((t) => (
          <button
            key={t.id}
            type="button"
            aria-pressed={t.id === id}
            onClick={() => setId(t.id)}
            className="rounded-md border border-kerb px-2.5 py-1.5 text-sm font-semibold text-chalk transition-[color,background-color,border-color,transform] hover:border-haze active:translate-y-px focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sodium aria-pressed:border-sodium aria-pressed:bg-sodium aria-pressed:text-asphalt"
          >
            {t.name}
          </button>
        ))}
      </div>
      <p className="mt-3 text-sm text-haze">
        {tracks.length} of {rounds} rounds.
        {missing.length > 0 &&
          ` ${missing.join(", ")} ${missing.length > 1 ? "are" : "is"} missing: OpenF1 has no position data for ${missing.length > 1 ? "them" : "it"}.`}
      </p>

      <div className="mt-8 grid gap-8 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <figure className="m-0">
          <div className="relative aspect-[4/3] overflow-hidden rounded-lg border border-kerb bg-asphalt">
            <TrackModelOutline model={model} />
            <TrackModelScene key={model.id} model={model} exaggeration={factor} onLive={setLive} />
          </div>
          <figcaption className="mt-3 text-sm text-haze">
            <span className="mb-1.5 flex flex-wrap gap-x-4 gap-y-1" aria-hidden="true">
              {SECTOR_TOKENS.map((t, k) => (
                <span key={t} className="inline-flex items-center gap-1.5 text-chalk">
                  <span className="h-1 w-4 rounded-full" style={{ background: `var(${t})` }} />
                  Sector {k + 1}
                </span>
              ))}
            </span>
            {live
              ? `Elevation is drawn at height x${factor}, ${factor} times taller than the plan. White bar: start/finish. Numbered pins are ${CORNERS_NOTE} Drag to turn, pinch or Ctrl+scroll to zoom.`
              : `Flat plan view, north up. White tick: start/finish. Numbered dots are ${CORNERS_NOTE}`}
          </figcaption>
        </figure>

        <section aria-labelledby="track-model-heading" className="flex min-w-0 flex-col gap-6">
          <div>
            <p className="text-sm text-haze">Round {roundOf(model.race_id)}, 2026</p>
            <h3 id="track-model-heading" className="mt-1 font-display text-2xl font-bold text-chalk">
              {model.race_name} · <span className="whitespace-nowrap">{model.name}</span>
            </h3>
            {HELD_AT[model.race_id] && <p className="mt-1 text-sm text-haze">{HELD_AT[model.race_id]}</p>}
          </div>

          <dl className="m-0 grid grid-cols-3 gap-3 sm:gap-4" aria-live="polite">
            <div>
              <dt className="text-sm text-haze">Length</dt>
              <dd className="m-0 font-display text-2xl font-extrabold sm:text-3xl tabular-nums text-chalk">
                {(model.length_m / 1000).toFixed(3)}<span className="text-lg sm:text-xl"> km</span>
              </dd>
            </div>
            <div>
              <dt className="text-sm text-haze">Height range</dt>
              <dd className="m-0 font-display text-2xl font-extrabold sm:text-3xl tabular-nums text-sodium">
                {model.elevation_m.toFixed(0)}<span className="text-lg sm:text-xl"> m</span>
              </dd>
            </div>
            <div>
              <dt className="text-sm text-haze">Corners</dt>
              <dd className="m-0 font-display text-2xl font-extrabold sm:text-3xl tabular-nums text-chalk">
                {model.corners.length}
              </dd>
            </div>
          </dl>
          <p className="-mt-3 text-sm text-haze">Height range is true metres, lowest to highest point, not exaggerated. Corners: detected, as on the model.</p>

          <div>
            <h4 id="track-picks" className="font-display text-lg font-bold text-chalk">APEX pre-race picks</h4>
            <ol aria-labelledby="track-picks" className="mt-2 flex flex-col gap-1">
              {picks.map((p) => (
                <li key={p.driver} className="flex items-center gap-2.5 px-2 py-1 text-sm text-chalk">
                  <span
                    aria-hidden="true"
                    className="size-3 shrink-0 rounded-full"
                    style={{ background: `var(${teamToken(p.team)}, var(--haze))` }}
                  />
                  <span className="w-10 font-semibold">{p.driver}</span>
                  <span className="min-w-0 flex-1 truncate text-haze">{p.team}</span>
                  <span className="tabular-nums">{(p.win * 100).toFixed(0)}% to win</span>
                </li>
              ))}
            </ol>
          </div>

          <div>
            <h4 id="track-podium" className="font-display text-lg font-bold text-chalk">Real podium</h4>
            <ol aria-labelledby="track-podium" className="mt-2 flex gap-2">
              {podium.map((d, i) => (
                <li
                  key={d}
                  className={`flex items-baseline gap-1.5 rounded-md border px-3 py-1.5 text-sm ${
                    i === 0 ? "border-sodium text-chalk" : "border-kerb text-chalk"
                  }`}
                >
                  <span className="text-haze">P{i + 1}</span>
                  <span className="font-semibold">{d}</span>
                </li>
              ))}
            </ol>
          </div>
        </section>
      </div>
      <p className="mt-8 max-w-3xl text-sm text-haze">
        Shapes and heights: OpenF1 car positions, one race lap. Here, {model.lap.driver} lap {model.lap.lap}, smoothed;
        sectors from that lap&apos;s sector times. Pre-race picks are APEX&apos;s walk-forward win probabilities, made
        before each race.
      </p>
    </Section>
  );
}
