import { pct } from "@/lib/format";

type Bar = { label: string; value: number };

/** Horizontal bars for probabilities; each row carries its value as text. */
export default function ProbabilityBars({ bars, label }: { bars: Bar[]; label: string }) {
  const max = Math.max(...bars.map((b) => b.value), 0.0001);
  return (
    <ul aria-label={label} className="space-y-2">
      {bars.map((b) => (
        <li key={b.label} className="grid grid-cols-[3.5rem_1fr_3.5rem] items-center gap-3 text-sm">
          <span className="font-medium text-chalk">{b.label}</span>
          <span className="h-3 rounded-sm bg-kerb" aria-hidden="true">
            <span
              className="block h-3 rounded-sm bg-series-1"
              style={{ width: `${(b.value / max) * 100}%` }}
            />
          </span>
          <span className="text-right tabular-nums text-haze">{pct(b.value)}</span>
        </li>
      ))}
    </ul>
  );
}
