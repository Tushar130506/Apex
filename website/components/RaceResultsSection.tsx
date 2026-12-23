"use client";

import { useState } from "react";
import { HELD_AT, results, type RaceResult } from "@/lib/data";
import { pct } from "@/lib/format";
import Section from "./Section";

/** 1 -> "1st", 2 -> "2nd", 11 -> "11th", 22 -> "22nd". */
export function ordinal(n: number): string {
  const teen = n % 100 >= 11 && n % 100 <= 13;
  const suffix = teen ? "th" : ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th";
  return `${n}${suffix}`;
}

/** A small round marker: full for the pick, half for a top-three pick, empty otherwise. */
function Dot({ fill }: { fill: "full" | "half" | "none" }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 10 10" className="h-2.5 w-2.5 shrink-0">
      <circle cx="5" cy="5" r="4" fill={fill === "full" ? "currentColor" : "none"} stroke="currentColor" strokeWidth="1.5" />
      {fill === "half" ? <path d="M5 1 A4 4 0 0 1 5 9 Z" fill="currentColor" /> : null}
    </svg>
  );
}

/** How the winner ranked in APEX's order, as a label with a shape, never colour alone. */
function Outcome({ race }: { race: RaceResult }) {
  if (race.correct) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded bg-sodium px-2 py-0.5 text-xs font-semibold text-asphalt">
        <Dot fill="full" /> Picked
      </span>
    );
  }
  if (race.winner_rank <= 3) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded border border-sodium/60 px-2 py-0.5 text-xs font-semibold text-chalk">
        <Dot fill="half" /> {ordinal(race.winner_rank)} pick
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded border border-kerb px-2 py-0.5 text-xs font-semibold text-haze">
      <Dot fill="none" /> {ordinal(race.winner_rank)} pick
    </span>
  );
}

export default function RaceResultsSection() {
  const { seasons, races } = results;
  const [season, setSeason] = useState(seasons[seasons.length - 1].season);
  const tally = seasons.find((s) => s.season === season)!;
  const rows = races.filter((r) => r.season === season);
  const total = seasons.reduce(
    (acc, s) => ({ races: acc.races + s.races, picked: acc.picked + s.picked, top: acc.top + s.top_three }),
    { races: 0, picked: 0, top: 0 },
  );

  return (
    <Section
      id="races"
      title="Every race: predicted against what happened"
      kicker={`All ${total.races} races from ${seasons[0].season} to ${seasons[seasons.length - 1].season}. Each forecast was made after qualifying, by a model retrained before that race on earlier races only. APEX's top pick won ${total.picked} of them; the winner was in its top three ${total.top} times.`}
    >
      <div role="group" aria-label="Season" className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-kerb bg-kerb sm:grid-cols-3 lg:grid-cols-6">
        {seasons.map((s) => (
          <button
            key={s.season}
            type="button"
            aria-pressed={s.season === season}
            onClick={() => setSeason(s.season)}
            className="group bg-asphalt px-4 py-4 text-left transition-colors hover:bg-asphalt-raised focus-visible:relative focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-sodium aria-pressed:bg-asphalt-raised"
          >
            <span className="block font-display text-lg font-bold text-chalk group-aria-pressed:text-sodium">{s.season}</span>
            <span className="mt-1 block font-display text-3xl font-extrabold tabular-nums text-chalk">
              {s.picked}
              <span className="text-lg font-semibold text-haze">/{s.races}</span>
            </span>
            <span className="block text-xs text-haze">winners picked</span>
            <span aria-hidden="true" className="mt-3 block h-1 overflow-hidden rounded-full bg-kerb">
              <span className="block h-full rounded-full bg-sodium" style={{ width: `${(s.picked / s.races) * 100}%` }} />
            </span>
          </button>
        ))}
      </div>

      <p className="mt-6 text-base text-chalk" aria-live="polite">
        <strong className="font-semibold">{season}:</strong> the top pick won{" "}
        {tally.picked} of {tally.races} races ({pct(tally.picked / tally.races, 0)}), and the winner was
        in APEX&apos;s top three {tally.top_three} times. For comparison, the pole-sitter won {tally.pole_won}.
      </p>

      <div className="mt-6 overflow-x-auto rounded-lg border border-kerb">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <caption className="sr-only">{`${season} races: APEX's pick against the actual winner`}</caption>
          <thead className="bg-asphalt-raised text-haze">
            <tr>
              <th scope="col" className="px-4 py-2.5 font-medium">Rd</th>
              <th scope="col" className="px-4 py-2.5 font-medium">Grand Prix</th>
              <th scope="col" className="px-4 py-2.5 font-medium">APEX pick</th>
              <th scope="col" className="px-4 py-2.5 font-medium">Winner</th>
              <th scope="col" className="px-4 py-2.5 text-right font-medium">APEX gave the winner</th>
              <th scope="col" className="px-4 py-2.5 font-medium">Result</th>
            </tr>
          </thead>
          <tbody className="text-chalk">
            {rows.map((r) => (
              <tr key={r.race_id} className="border-t border-kerb">
                <td className="px-4 py-2.5 tabular-nums text-haze">{r.round}</td>
                <th scope="row" className="px-4 py-2.5 font-medium">
                  {r.name.replace(/ Grand Prix$/, "")}
                  {HELD_AT[r.race_id] ? <span className="block text-xs font-normal text-haze">{HELD_AT[r.race_id]}</span> : null}
                </th>
                <td className="whitespace-nowrap px-4 py-2.5">
                  <span className="font-semibold">{r.pick}</span>{" "}
                  <span className="tabular-nums text-haze">{pct(r.pick_probability, 0)}</span>
                </td>
                <td className="px-4 py-2.5">
                  <span className="font-semibold">{r.winner}</span>{" "}
                  <span className="text-haze">
                    {r.winner_team}
                    {r.winner_grid ? `, from P${r.winner_grid}` : ", from the pit lane"}
                  </span>
                </td>
                <td className="px-4 py-2.5 text-right tabular-nums">{pct(r.winner_probability)}</td>
                <td className="px-4 py-2.5"><Outcome race={r} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-4 max-w-3xl text-sm leading-relaxed text-haze">
        These are backtest forecasts, rebuilt race by race without looking ahead. The forecasts that were
        committed to git before a race was run are scored separately in the report.
      </p>
    </Section>
  );
}
