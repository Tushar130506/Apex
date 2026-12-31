import type { ReactNode } from "react";
import { headline } from "@/lib/data";
import { HERO_CIRCUIT } from "@/lib/circuits";
import { DASHBOARD_URL, GITHUB_URL, REPORT_URL } from "@/lib/links";
import { results } from "@/lib/results";
import HeroCircuit from "./HeroCircuit";

/** The headline beside the opening circuit. The page passes the circuit in as `children`, so that only the circuit sends scripts. */
export default function Hero({ children }: { children?: ReactNode }) {
  const picked = results.races.filter((r) => r.correct).length;
  return (
    <header id="top" className="relative">
      <div className="container grid min-h-[calc(100svh-4rem)] items-center gap-[var(--space-xl)] py-[var(--space-2xl)] lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="relative z-[1] max-w-xl">
          <h1 className="max-w-[14ch] text-[length:var(--text-hero)] leading-[1.02] text-ink">
            The winner, called before lights out.
          </h1>
          <p className="mt-[var(--space-lg)] max-w-[40ch] text-[length:var(--text-lead)] leading-relaxed text-ink-2">
            APEX picked {picked} of {headline.races} Grand Prix winners, each from earlier races only.
          </p>
          <div className="mt-[var(--space-xl)] flex flex-wrap items-center gap-x-[var(--space-lg)] gap-y-[var(--space-sm)]">
            <a
              href={GITHUB_URL}
              className="inline-flex min-h-12 items-center rounded-[var(--radius-card)] bg-accent px-[var(--space-lg)] text-base font-semibold text-accent-ink transition-[background-color,transform] duration-[var(--dur-short)] ease-[var(--ease-out)] hover:bg-focus active:translate-y-px"
            >
              View the code on GitHub
            </a>
            <a
              href={REPORT_URL}
              className="inline-flex min-h-12 items-center text-base font-semibold text-ink underline decoration-rule-strong underline-offset-[0.3em] transition-colors duration-[var(--dur-short)] hover:decoration-ink"
            >
              Read the full report
            </a>
            {DASHBOARD_URL ? (
              <a href={DASHBOARD_URL} className="inline-flex min-h-12 items-center text-base font-semibold text-ink underline decoration-rule-strong underline-offset-[0.3em]">
                Open the live dashboard
              </a>
            ) : null}
          </div>
        </div>

        {children ?? <HeroCircuit {...HERO_CIRCUIT} />}
      </div>
    </header>
  );
}
