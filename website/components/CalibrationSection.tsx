import { calibration } from "@/lib/data";
import { bandLabel, pct } from "@/lib/format";
import CalibrationChart from "./CalibrationChart";
import Section from "./Section";

export default function CalibrationSection() {
  const { win, podium } = calibration;
  const top = podium[podium.length - 1];
  return (
    <Section
      id="calibration"
      title="Do the probabilities mean what they say?"
      kicker="Forecasts are grouped by the probability the model gave. If it is well calibrated, drivers given about 20% win about 20% of the time, so points sit on the dashed diagonal."
    >
      <CalibrationChart win={win} podium={podium} />
      <p className="mt-6 max-w-3xl text-muted">
        Known weakness: drivers given the highest podium probabilities reach the
        podium less often than predicted ({bandLabel(top.band)} band: {pct(top.predicted)} predicted,{" "}
        {pct(top.observed)} observed).
      </p>
      <div className="mt-8 grid gap-8 lg:grid-cols-2">
        {[
          { name: "Win", bins: win },
          { name: "Podium", bins: podium },
        ].map(({ name, bins }) => (
          <div key={name} className="overflow-x-auto rounded-[var(--radius-card)] border border-rule">
            <table className="w-full min-w-[22rem] text-left text-sm">
              <caption className="bg-paper-2 px-4 py-3 text-left font-medium text-ink">
                {name} calibration by probability band
              </caption>
              <thead className="text-muted">
                <tr className="border-t border-rule">
                  <th scope="col" className="px-4 py-2 font-medium">Band</th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">Forecasts</th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">Predicted</th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">Observed</th>
                </tr>
              </thead>
              <tbody className="text-ink">
                {bins.map((b) => (
                  <tr key={b.band} className="border-t border-rule">
                    <th scope="row" className="px-4 py-2 font-normal">{bandLabel(b.band)}</th>
                    <td className="px-4 py-2 text-right tabular-nums">{b.rows}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{pct(b.predicted)}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{pct(b.observed)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </div>
    </Section>
  );
}
