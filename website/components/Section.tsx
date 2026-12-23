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
    <section
      id={id}
      aria-labelledby={headingId}
      className="border-t border-kerb py-16 sm:py-24"
    >
      <div className="mx-auto max-w-6xl px-5 sm:px-8">
        <header className="mb-10 max-w-2xl">
          <h2
            id={headingId}
            className="font-display text-3xl font-bold tracking-tight text-chalk sm:text-4xl"
          >
            {title}
          </h2>
          {kicker ? (
            <p className="mt-3 text-lg leading-relaxed text-haze">{kicker}</p>
          ) : null}
        </header>
        {children}
      </div>
    </section>
  );
}
