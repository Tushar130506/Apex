import type { ReactNode } from "react";

export type SectionId =
  | "results"
  | "races"
  | "calibration"
  | "example"
  | "championship"
  | "laps"
  | "tracks"
  | "strategy"
  | "checks"
  | "how"
  | "limits";

type Props = {
  id: SectionId;
  title: string;
  /** One plain sentence under the title saying what the section shows. */
  kicker?: string;
  children: ReactNode;
};

/** A page section with a heading; the Nav links to it by `id`. */
export default function Section({ id, title, kicker, children }: Props) {
  const headingId = `${id}-heading`;
  return (
    <section id={id} aria-labelledby={headingId} className="py-[var(--section-gap-s)]">
      <div className="container">
        <header className="mb-[var(--space-2xl)] grid gap-[var(--space-lg)] border-t border-rule pt-[var(--space-lg)] lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:items-end">
          <h2 id={headingId} className="text-[length:var(--text-section)] text-ink">
            {title}
          </h2>
          {kicker ? <p className="max-w-[52ch] text-[length:var(--text-lead)] leading-relaxed text-muted">{kicker}</p> : null}
        </header>
        {children}
      </div>
    </section>
  );
}
