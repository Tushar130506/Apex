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
    <article
      aria-labelledby={id}
      className="flex flex-col gap-3 bg-asphalt-raised p-6 sm:p-8"
    >
      <h3 id={id} className="text-base font-medium text-haze">
        {title}
      </h3>
      <p className="font-display text-6xl font-bold leading-none tracking-tight text-chalk sm:text-7xl">
        {figure}
      </p>
      <p className="leading-relaxed text-chalk/90">{comparison}</p>
      {detail || verdict ? (
        <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-2 pt-2">
          {verdict}
          {detail ? <span className="text-sm text-haze">{detail}</span> : null}
        </div>
      ) : null}
    </article>
  );
}
