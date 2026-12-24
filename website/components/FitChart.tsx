"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export type FitBar = {
  /** Short label (the row number in the table). */
  label: string;
  name: string;
  in_sample: number;
  out_of_sample: number;
  published: boolean;
};

const axisTick = { fill: "var(--color-muted)", fontSize: 12 };

type TipProps = { active?: boolean; payload?: { payload?: FitBar }[] };

function ChartTooltip({ active, payload }: TipProps) {
  const p = payload?.[0]?.payload;
  if (!active || !p) return null;
  return (
    <div className="max-w-[16rem] rounded border border-rule bg-paper-2 p-3 text-sm text-ink">
      <p className="font-medium">{p.name}</p>
      <p>In-sample {p.in_sample.toFixed(3)}</p>
      <p>Out-of-sample {p.out_of_sample.toFixed(3)}</p>
    </div>
  );
}

/** In-sample against out-of-sample log loss per variant; the published one is outlined. */
export default function FitChart({ bars }: { bars: FitBar[] }) {
  return (
    <div className="h-[340px] w-full" aria-hidden="true">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={bars} margin={{ top: 8, right: 12, bottom: 24, left: 0 }}>
          <CartesianGrid stroke="var(--color-rule)" strokeDasharray="2 4" vertical={false} />
          <XAxis
            dataKey="label"
            interval={0}
            tick={axisTick}
            stroke="var(--color-rule)"
            label={{ value: "Variant (row in table)", position: "insideBottom", offset: -14, fill: "var(--color-muted)", fontSize: 12 }}
          />
          <YAxis tick={axisTick} stroke="var(--color-rule)" width={44} tickFormatter={(v: number) => v.toFixed(1)} />
          <Tooltip content={<ChartTooltip />} cursor={{ fill: "rgba(232,238,241,0.06)" }} />
          <Legend verticalAlign="top" height={28} wrapperStyle={{ color: "var(--color-ink)", fontSize: 13 }} />
          <Bar name="In-sample log loss" dataKey="in_sample" fill="var(--color-series-2)" isAnimationActive={false}>
            {bars.map((b) => (
              <Cell key={b.label} stroke={b.published ? "var(--color-ink)" : "none"} strokeWidth={b.published ? 2 : 0} />
            ))}
          </Bar>
          <Bar name="Out-of-sample log loss" dataKey="out_of_sample" fill="var(--color-series-1)" isAnimationActive={false}>
            {bars.map((b) => (
              <Cell key={b.label} stroke={b.published ? "var(--color-ink)" : "none"} strokeWidth={b.published ? 2 : 0} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
