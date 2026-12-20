"use client";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CalibrationBin } from "@/lib/data";
import { bandLabel, pct } from "@/lib/format";

type Props = { win: CalibrationBin[]; podium: CalibrationBin[] };

type Point = { predicted: number; observed: number; rows: number; band: string };

const toPoints = (bins: CalibrationBin[]): Point[] =>
  bins.map((b) => ({ predicted: b.predicted, observed: b.observed, rows: b.rows, band: b.band }));

const axisTick = { fill: "#9aabb6", fontSize: 12 };

type TipProps = {
  active?: boolean;
  payload?: { name?: string; payload?: Point }[];
};

function ChartTooltip({ active, payload }: TipProps) {
  const item = payload?.[0];
  if (!active || !item?.payload) return null;
  const p = item.payload;
  return (
    <div className="rounded border border-kerb bg-asphalt-raised p-3 text-sm text-chalk">
      <p className="font-medium">{item.name}, band {bandLabel(p.band)}</p>
      <p>Predicted {pct(p.predicted)}</p>
      <p>Observed {pct(p.observed)}</p>
      <p>{p.rows} forecasts</p>
    </div>
  );
}

/** Predicted against observed frequency for win and podium, with the diagonal. */
export default function CalibrationChart({ win, podium }: Props) {
  return (
    <div className="h-[340px] w-full" aria-hidden="true">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart margin={{ top: 8, right: 12, bottom: 24, left: 0 }}>
          <CartesianGrid stroke="#2a3a46" strokeDasharray="2 4" />
          <XAxis
            type="number"
            dataKey="predicted"
            domain={[0, 1]}
            ticks={[0, 0.25, 0.5, 0.75, 1]}
            tickFormatter={(v: number) => pct(v, 0)}
            tick={axisTick}
            stroke="#2a3a46"
            label={{ value: "Predicted probability", position: "insideBottom", offset: -14, fill: "#9aabb6", fontSize: 12 }}
          />
          <YAxis
            type="number"
            dataKey="observed"
            domain={[0, 1]}
            ticks={[0, 0.25, 0.5, 0.75, 1]}
            tickFormatter={(v: number) => pct(v, 0)}
            tick={axisTick}
            stroke="#2a3a46"
            width={44}
          />
          <ReferenceLine
            segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
            stroke="#9aabb6"
            strokeDasharray="6 4"
            label={{ value: "perfect calibration", position: "insideBottomRight", fill: "#9aabb6", fontSize: 12 }}
          />
          <Tooltip content={<ChartTooltip />} />
          <Legend verticalAlign="top" height={28} wrapperStyle={{ color: "#e8eef1", fontSize: 13 }} />
          <Line
            name="Win"
            data={toPoints(win)}
            dataKey="observed"
            stroke="var(--color-series-1)"
            strokeWidth={2}
            dot={{ r: 4, fill: "var(--color-series-1)" }}
            isAnimationActive={false}
          />
          <Line
            name="Podium"
            data={toPoints(podium)}
            dataKey="observed"
            stroke="var(--color-series-2)"
            strokeWidth={2}
            strokeDasharray="2 3"
            dot={{ r: 4, fill: "var(--color-series-2)", strokeWidth: 0 }}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
