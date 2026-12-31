import Chart, { across, up } from "./Chart";

export type FitBar = {
  /** Short label (the row number in the table). */
  label: string;
  name: string;
  in_sample: number;
  out_of_sample: number;
  published: boolean;
};

const IN = "var(--color-series-2)", OUT = "var(--color-series-1)";

/** In-sample against out-of-sample log loss per variant; the published one is outlined. */
export default function FitChart({ bars }: { bars: FitBar[] }) {
  const most = Math.max(...bars.flatMap((b) => [b.in_sample, b.out_of_sample]));
  const step = Math.ceil(most / 4 / 0.1) * 0.1;
  const top = step * 4, slot = 1 / bars.length;
  return (
    <Chart
      legend={[{ name: "In-sample log loss", colour: IN, shape: "block" }, { name: "Out-of-sample log loss", colour: OUT, shape: "block" }]}
      yTicks={[0, 1, 2, 3, 4].map((n) => ({ at: n / 4, label: (n * step).toFixed(1) }))}
      xTicks={bars.map((b, i) => ({ at: (i + 0.5) * slot, label: b.label }))}
      xLabel="Variant (row in table)"
    >
      {bars.map((b, i) => (
        <g key={b.label} data-bar={b.label}>
          <title>{`${b.name}: in-sample ${b.in_sample.toFixed(3)}, out-of-sample ${b.out_of_sample.toFixed(3)}`}</title>
          {([[b.in_sample, IN, 0.1], [b.out_of_sample, OUT, 0.525]] as const).map(([value, colour, left]) => (
            <rect
              key={colour}
              x={across((i + left) * slot)}
              width={across(0.375 * slot)}
              y={up(value / top)}
              height={across(value / top)}
              fill={colour}
              stroke={b.published ? "var(--color-ink)" : undefined}
              strokeWidth={b.published ? 2 : undefined}
            />
          ))}
        </g>
      ))}
    </Chart>
  );
}
