import type { ReactNode } from "react";

/** One mark in the legend: a line with a ring, or a filled block. */
type Key = { name: string; colour: string; shape: "line" | "block" };

type Props = {
  legend: Key[];
  /** Horizontal lines and their labels; `at` is the height as a fraction of the plot. */
  yTicks: { at: number; label: string }[];
  /** Labels under the plot; `at` is the distance from the left as a fraction. */
  xTicks: { at: number; label: string; line?: boolean }[];
  xLabel: string;
  children: ReactNode;
};

/** A fraction as an SVG length, so the plot fits any width while its text and dots keep their size. */
export const across = (x: number) => `${+(x * 100).toFixed(3)}%`;
/** The same, measured up from the bottom. */
export const up = (y: number) => across(1 - y);

/** Frame, grid and labels shared by the two charts. Drawn when the site is built: no script draws it in the browser. */
export default function Chart({ legend, yTicks, xTicks, xLabel, children }: Props) {
  return (
    <div className="relative h-[340px] w-full" aria-hidden="true">
      <p className="absolute inset-x-0 top-2 text-center text-[13px] leading-normal">
        {legend.map((k) => (
          <span key={k.name} className="mx-[5px] inline-block whitespace-nowrap" style={{ color: k.colour }}>
            <svg viewBox="0 0 32 32" className="mr-1 inline-block h-3.5 w-3.5 align-middle">
              {k.shape === "line"
                ? <path d="M0 16H10.7M21.3 16H32M10.7 16a5.3 5.3 0 1 0 10.6 0a5.3 5.3 0 1 0-10.6 0" fill="none" stroke="currentColor" strokeWidth="4" />
                : <path d="M0 4h32v24H0z" fill="currentColor" />}
            </svg>
            {k.name}
          </span>
        ))}
      </p>
      <svg className="absolute bottom-[54px] left-11 right-3 top-9 overflow-visible" style={{ width: "calc(100% - 56px)", height: 250 }} fontSize="12" fill="var(--color-muted)">
        {yTicks.map((t) => (
          <g key={t.label}>
            <line x1="0" x2="100%" y1={up(t.at)} y2={up(t.at)} stroke="var(--color-rule)" strokeDasharray="2 4" />
            <line x1="-6" x2="0" y1={up(t.at)} y2={up(t.at)} stroke="var(--color-rule)" />
            <text x="-8" y={up(t.at)} dy="0.355em" textAnchor="end">{t.label}</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <g key={t.label}>
            {t.line ? <line x1={across(t.at)} x2={across(t.at)} y1="0" y2="100%" stroke="var(--color-rule)" strokeDasharray="2 4" /> : null}
            <svg x={across(t.at)} y="100%" className="overflow-visible">
              <line y2="6" stroke="var(--color-rule)" />
              <text y="8" dy="0.71em" textAnchor="middle">{t.label}</text>
            </svg>
          </g>
        ))}
        <path d="M0 0V250" stroke="var(--color-rule)" />
        <line x1="0" x2="100%" y1="100%" y2="100%" stroke="var(--color-rule)" />
        <text x="50%" y="294" textAnchor="middle">{xLabel}</text>
        {children}
      </svg>
    </div>
  );
}
