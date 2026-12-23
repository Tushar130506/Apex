import type { TrackModel } from "@/lib/data";
import { SECTOR_TOKENS, outlineMarks, outlinePath } from "@/lib/trackModel";

/**
 * Flat SVG plan of the circuit, north up, coloured by sector, with the
 * start/finish tick and numbered detected corners: shown before WebGL
 * starts and whenever it cannot.
 */
export default function TrackModelOutline({ model }: { model: TrackModel }) {
  const box = 120;
  const d = outlinePath(model, box);
  const { start, corners } = outlineMarks(model, box);
  const segs = d.slice(1, -1).split("L");
  const n = segs.length;
  const bounds = [...model.sectors, n];
  return (
    <svg viewBox={`0 0 ${box} ${box}`} className="absolute inset-0 m-auto h-[86%] w-[86%] overflow-visible" aria-hidden="true">
      <path d={d} fill="none" stroke="var(--kerb-line)" strokeWidth="3.5" strokeLinejoin="round" />
      {model.sectors.map((first, k) => {
        const part = segs.slice(first, bounds[k + 1] + 1);
        if (k === model.sectors.length - 1) part.push(segs[0]);
        return (
          <path
            key={k}
            d={"M" + part.join("L")}
            fill="none"
            stroke={`var(${SECTOR_TOKENS[k]})`}
            strokeWidth="1"
            strokeLinejoin="round"
          />
        );
      })}
      <line data-mark="start" {...start} stroke="var(--chalk)" strokeWidth="1.4" strokeLinecap="round" />
      {corners.map((c) => (
        <g key={c.n} data-mark="corner">
          <circle cx={c.x} cy={c.y} r="1" fill="var(--chalk)" />
          <circle cx={c.lx} cy={c.ly} r="3.3" fill="var(--chalk)" />
          <text
            x={c.lx}
            y={c.ly}
            dy="0.36em"
            textAnchor="middle"
            fontSize="4.2"
            fontWeight="700"
            fill="var(--asphalt)"
            className="font-sans"
          >
            {c.n}
          </text>
        </g>
      ))}
    </svg>
  );
}
