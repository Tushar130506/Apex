import type { ReactNode } from "react";

type Props = {
  /** Short name of the measure; also the card's accessible name. */
  title: string;
  /** The headline figure, already formatted. */
  figure: string;
  /** What the figure is compared against, in plain words. */
  comparison: ReactNode;
  /** Difference and its 95% interval, already formatted. */
  detail?: string;
  /** Verdict badge, for comparisons that have one. */
  verdict?: ReactNode;
};

export default function StatCard({ title, figure, comparison, detail, verdict }: Props) {
  const id = `stat-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
  return (
    <article aria-labelledby={id} className="flex flex-col gap-[var(--space-sm)] border-t border-rule pt-[var(--space-lg)]">
      <h3 id={id} className="font-body text-base font-semibold text-muted">
        {title}
      </h3>
      <p className="figure text-[length:var(--text-figure)] leading-none font-normal tracking-[-0.03em] text-ink">
        {figure}
      </p>
      <p className="max-w-[44ch] leading-relaxed text-ink-2">{comparison}</p>
      {detail || verdict ? (
        <div className="mt-auto flex flex-wrap items-center gap-x-[var(--space-sm)] gap-y-[var(--space-xs)] pt-[var(--space-xs)]">
          {verdict}
          {detail ? <span className="text-sm text-muted">{detail}</span> : null}
        </div>
      ) : null}
    </article>
  );
}
