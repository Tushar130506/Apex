import { raceForecast } from "@/lib/data";
import { pct } from "@/lib/format";
import ProbabilityBars from "./ProbabilityBars";
import Section from "./Section";

export default function RaceForecastSection() {
  const { track, mode, trained_on_races, drivers } = raceForecast;
  const top = drivers.slice(0, 10);
  return (
    <Section
      id="example"
      title={`A past forecast: ${track}, ${mode}`}
      kicker={`Made from ${trained_on_races} earlier races. Shown as an example of output, not a current prediction.`}
    >
      <div className="grid gap-10 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <div>
          <h3 className="mb-4 text-base font-medium text-haze">
            Win probability, top 10
          </h3>
          <ProbabilityBars
            label="Win probability for the top 10 drivers"
            bars={top.map((d) => ({ label: d.driver, value: d.win }))}
          />
        </div>
        <div className="overflow-x-auto rounded-lg border border-kerb">
          <table className="w-full min-w-[34rem] text-left text-sm">
            <caption className="bg-asphalt-raised px-4 py-3 text-left font-medium text-chalk">
              Full forecast by driver
            </caption>
            <thead className="text-haze">
              <tr className="border-t border-kerb">
                <th scope="col" className="px-4 py-2 font-medium">Pos</th>
                <th scope="col" className="px-4 py-2 font-medium">Driver</th>
                <th scope="col" className="px-4 py-2 font-medium">Team</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">Grid</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">Win</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">Podium</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">Points finish</th>
              </tr>
            </thead>
            <tbody className="text-chalk">
              {drivers.map((d) => (
                <tr key={d.driver} className="border-t border-kerb">
                  <td className="px-4 py-2 tabular-nums">{d.position}</td>
                  <th scope="row" className="px-4 py-2 font-medium">{d.driver}</th>
                  <td className="px-4 py-2 text-haze">{d.team}</td>
                  <td className="px-4 py-2 text-right tabular-nums">{d.grid ?? "PIT"}</td>
                  <td className="px-4 py-2 text-right tabular-nums">{pct(d.win)}</td>
                  <td className="px-4 py-2 text-right tabular-nums">{pct(d.podium)}</td>
                  <td className="px-4 py-2 text-right tabular-nums">{pct(d.points)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </Section>
  );
}
