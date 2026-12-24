import { season as seasonData } from "@/lib/data";
import type { Season } from "@/lib/data";
import ProbabilityBars from "./ProbabilityBars";
import Section from "./Section";

const pts = (x: number) => x.toFixed(0);

export default function ChampionshipSection({ season = seasonData }: { season?: Season }) {
  const clinched = season.drivers.find((d) => d.title_status === "clinched");
  const left = season.remaining.length;
  const kicker =
    `Season forecast made after round ${season.completed_races}` +
    (left > 0 ? `, with ${left} to go: ${season.remaining.map((r) => r.track).join(", ")}.` : ".");
  const byExpected = [...season.drivers].sort((a, b) => b.expected_points - a.expected_points);

  if (clinched) {
    const top = byExpected.slice(0, 10);
    return (
      <Section id="championship" title={`${clinched.driver} has clinched the ${season.season} title`} kicker={kicker}>
        <p className="mb-6 max-w-2xl text-lg leading-relaxed text-ink">
          With the title decided, odds would only read 100% and 0%. The table shows
          where each driver is expected to finish on points instead, with the range
          the simulation covers (5th to 95th percentile).
        </p>
        <div className="overflow-x-auto rounded-[var(--radius-card)] border border-rule">
          <table className="w-full min-w-[34rem] text-left text-sm">
            <caption className="bg-paper-2 px-4 py-3 text-left font-medium text-ink">
              Expected final points, top 10
            </caption>
            <thead className="text-muted">
              <tr className="border-t border-rule">
                <th scope="col" className="px-4 py-2 font-medium">Driver</th>
                <th scope="col" className="px-4 py-2 font-medium">Team</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">Points now</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">Expected final</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">5% to 95% range</th>
              </tr>
            </thead>
            <tbody className="text-ink">
              {top.map((d) => (
                <tr key={d.driver} className="border-t border-rule">
                  <th scope="row" className="px-4 py-2 font-medium">{d.driver}</th>
                  <td className="px-4 py-2 text-muted">{d.team}</td>
                  <td className="px-4 py-2 text-right tabular-nums">{pts(d.current_points)}</td>
                  <td className="px-4 py-2 text-right tabular-nums">{pts(d.expected_points)}</td>
                  <td className="px-4 py-2 text-right tabular-nums">
                    {pts(d.points_p05)} to {pts(d.points_p95)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
    );
  }

  const contenders = season.drivers
    .filter((d) => d.win_probability > 0)
    .sort((a, b) => b.win_probability - a.win_probability);
  return (
    <Section id="championship" title={`${season.season} championship`} kicker={kicker}>
      <h3 className="mb-4 text-xl font-semibold text-ink">Title odds</h3>
      <ProbabilityBars
        label="Title odds by driver"
        bars={contenders.map((d) => ({ label: d.driver, value: d.win_probability }))}
      />
    </Section>
  );
}
