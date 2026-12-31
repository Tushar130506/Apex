import type { CalibrationBin } from "@/lib/data";
import { bandLabel, pct } from "@/lib/format";
import Chart, { across, up } from "./Chart";

type Props = { win: CalibrationBin[]; podium: CalibrationBin[] };

const WIN = "var(--color-series-1)", PODIUM = "var(--color-series-2)";
const quarters = [0, 0.25, 0.5, 0.75, 1].map((at) => ({ at, label: pct(at, 0), line: true }));

function Series({ name, bins, colour, dash }: { name: string; bins: CalibrationBin[]; colour: string; dash?: string }) {
  return (
    <g data-series={name}>
      {bins.slice(1).map((b, i) => (
        <line
          key={b.band}
          x1={across(bins[i].predicted)}
          y1={up(bins[i].observed)}
          x2={across(b.predicted)}
          y2={up(b.observed)}
          stroke={colour}
          strokeWidth="2"
          strokeDasharray={dash}
        />
      ))}
      {bins.map((b) => (
        <circle key={b.band} cx={across(b.predicted)} cy={up(b.observed)} r={dash ? 4 : 5} fill={colour}>
          <title>{`${name}, band ${bandLabel(b.band)}: predicted ${pct(b.predicted)}, observed ${pct(b.observed)}, ${b.rows} forecasts`}</title>
        </circle>
      ))}
    </g>
  );
}

/** Predicted against observed frequency for win and podium, with the diagonal. */
export default function CalibrationChart({ win, podium }: Props) {
  return (
    <Chart
      legend={[{ name: "Podium", colour: PODIUM, shape: "line" }, { name: "Win", colour: WIN, shape: "line" }]}
      yTicks={quarters}
      xTicks={quarters}
      xLabel="Predicted probability"
    >
      <line x1="0" y1="100%" x2="100%" y2="0" stroke="var(--color-muted)" strokeDasharray="6 4" />
      <text x="100%" dx="-5" y="100%" dy="-5" textAnchor="end">perfect calibration</text>
      <Series name="Win" bins={win} colour={WIN} />
      <Series name="Podium" bins={podium} colour={PODIUM} dash="2 3" />
    </Chart>
  );
}
