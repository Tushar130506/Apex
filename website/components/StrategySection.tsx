import type { ReactNode } from "react";
import { strategy } from "@/lib/data";
import type { MeanInterval } from "@/lib/data";
import { interval, pct, points } from "@/lib/format";
import Section from "./Section";
import VerdictBadge from "./VerdictBadge";
import CarStage from "./CarStage";

const laps = (x: number) => x.toFixed(1);

type Row = {
  name: string;
  stopCount?: MeanInterval;
  firstStop?: MeanInterval;
  compound?: MeanInterval;
};

function Cell({ value, f }: { value?: MeanInterval; f: (x: number) => string }) {
  if (!value) {
    return (
      <td className="px-4 py-3 text-right text-muted">
        <span aria-label="not available">n/a</span>
      </td>
    );
  }
  return (
    <td className="px-4 py-3 text-right tabular-nums">
      <span className="block text-ink">{f(value.mean)}</span>
      <span className="block text-xs text-muted">
        {f(value.low)} to {f(value.high)}
      </span>
    </td>
  );
}

/** The page passes the car in as `children`, so that only the car sends scripts. */
export default function StrategySection({ children }: { children?: ReactNode }) {
  const s = strategy;
  const rows: Row[] = [
    {
      name: "Simulator, tuned on 2024",
      stopCount: s.stop_count.simulator_tuned,
      firstStop: s.first_stop_error_laps.simulator_tuned,
      compound: s.compound.simulator_tuned,
    },
    {
      name: "Simulator, untuned",
      stopCount: s.stop_count.simulator_untuned,
      firstStop: s.first_stop_error_laps.simulator_untuned,
      compound: s.compound.simulator_untuned,
    },
    {
      name: "Repeat last year",
      stopCount: s.stop_count.last_year_same_circuit,
      firstStop: s.first_stop_error_laps.last_year_same_circuit,
      compound: s.compound.last_year_same_circuit,
    },
    {
      name: "Always one stop / always hard",
      stopCount: s.stop_count.always_one_stop,
      compound: s.compound.always_hard,
    },
  ];
  return (
    <Section
      id="strategy"
      title="Can it plan pit stops?"
      kicker={`A lap-by-lap simulator was scored on ${s.races} races (${s.drivers} driver entries) against simple rules. Each cell shows the mean and its 95% interval.`}
    >
      {children ?? <CarStage />}
      <div className="overflow-x-auto rounded-[var(--radius-card)] border border-rule">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <caption className="bg-paper-2 px-4 py-3 text-left font-medium text-ink">
            Strategy simulator against simple rules
          </caption>
          <thead className="text-muted">
            <tr className="border-t border-rule">
              <th scope="col" className="px-4 py-2 font-medium">Approach</th>
              <th scope="col" className="px-4 py-2 text-right font-medium">Stop count right</th>
              <th scope="col" className="px-4 py-2 text-right font-medium">First stop laps off</th>
              <th scope="col" className="px-4 py-2 text-right font-medium">Compound right</th>
            </tr>
          </thead>
          <tbody className="text-ink">
            {rows.map((r) => (
              <tr key={r.name} className="border-t border-rule">
                <th scope="row" className="px-4 py-3 font-medium">{r.name}</th>
                <Cell value={r.stopCount} f={pct} />
                <Cell value={r.firstStop} f={laps} />
                <Cell value={r.compound} f={pct} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul className="mt-8 grid max-w-3xl gap-4">
        <li className="border-t border-rule pt-[var(--space-md)]">
          <p className="font-medium text-ink">
            First stop closer than last year: <VerdictBadge difference={s.first_stop_closer_than_last_year} />
          </p>
          <p className="mt-2 text-sm text-muted">
            {laps(s.first_stop_closer_than_last_year.mean)} laps closer on average,{" "}
            {interval(s.first_stop_closer_than_last_year, laps)}.
          </p>
        </li>
        <li className="border-t border-rule pt-[var(--space-md)]">
          <p className="font-medium text-ink">
            Stop count against always one stop: <VerdictBadge difference={s.stop_count_vs_one_stop} />
          </p>
          <p className="mt-2 text-sm text-muted">
            {points(s.stop_count_vs_one_stop.mean)} on average,{" "}
            {interval(s.stop_count_vs_one_stop, points)}.
          </p>
        </li>
      </ul>
      <p className="mt-6 max-w-3xl text-muted">
        These settings were chosen after earlier versions had been scored on the
        same {s.races} dry races, so the held-out figures are supportive, not
        decisive, and the tuning step adds little.
      </p>
      <p className="mt-6 max-w-3xl text-muted">
        On compound choice it is no better than always hard.
      </p>
    </Section>
  );
}
