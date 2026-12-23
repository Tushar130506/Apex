import { headline } from "@/lib/data";
import { pct } from "@/lib/format";
import HeroAirflow from "./three/HeroAirflow";
import { DASHBOARD_URL, GITHUB_URL, REPORT_URL } from "@/lib/links";

/**
 * A corner seen from above: track edges, the racing line running wide,
 * clipping the inside kerb at the apex, and running wide again.
 */
function RacingLine() {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 400 320"
      className="h-auto w-full"
      fill="none"
    >
      {/* track edges */}
      <path d="M20 40 H170 A170 170 0 0 1 340 210 V320" stroke="var(--kerb-line)" strokeWidth="2" />
      <path d="M20 140 H150 A90 90 0 0 1 240 230 V320" stroke="var(--kerb-line)" strokeWidth="2" />
      {/* inside kerb at the apex */}
      <path
        d="M196 152 A90 90 0 0 1 224 180"
        stroke="var(--haze)"
        strokeWidth="6"
        strokeDasharray="6 6"
      />
      {/* racing line: wide entry, apex, wide exit */}
      <path
        d="M20 50 C120 50 180 120 214 164 C250 212 330 240 330 320"
        stroke="var(--sodium)"
        strokeWidth="3"
        strokeLinecap="round"
      />
      <circle cx="214" cy="164" r="7" fill="var(--sodium)" />
      <circle cx="214" cy="164" r="15" stroke="var(--sodium)" strokeOpacity="0.4" strokeWidth="2" />
    </svg>
  );
}

const buttonBase =
  "inline-flex items-center rounded-md px-4 py-2.5 text-sm font-semibold transition-colors";

export default function Hero() {
  return (
    <header id="top" className="relative overflow-hidden md:min-h-[44rem]">
      <HeroAirflow fallback={<RacingLine />} />
      <div className="pointer-events-none relative mx-auto grid max-w-6xl items-center gap-10 px-5 pb-16 pt-14 sm:px-8 sm:pb-24 sm:pt-20 md:grid-cols-[1.2fr_1fr]">
        <div className="pointer-events-auto">
          <h1 className="font-display text-[clamp(5rem,22vw,11rem)] font-extrabold leading-[0.85] tracking-tight text-chalk">
            APEX
          </h1>
          <p className="mt-6 font-display text-2xl font-medium leading-snug text-sodium sm:text-3xl">
            Formula 1 race forecasting and pit-strategy simulation
          </p>
          <p className="mt-5 max-w-xl text-lg leading-relaxed text-chalk/90">
            Win, podium and points probabilities for every driver, and
            Monte-Carlo pit strategy, each tested only on races it had not
            seen.
          </p>
          <dl className="mt-7 grid max-w-xl grid-cols-3 gap-px overflow-hidden rounded-lg border border-kerb bg-kerb">
            {[
              { value: pct(headline.winner_accuracy.model, 0), label: "race winners picked" },
              { value: pct(headline.winner_in_top_three, 0), label: "winner in top 3 picks" },
              { value: String(headline.races), label: `races, ${headline.first_season} to ${headline.last_season}` },
            ].map((s) => (
              <div key={s.label} className="bg-asphalt/80 px-4 py-3 backdrop-blur">
                <dt className="sr-only">{s.label}</dt>
                <dd className="font-display text-3xl font-extrabold tabular-nums text-sodium sm:text-4xl">{s.value}</dd>
                <dd aria-hidden="true" className="mt-0.5 text-xs leading-snug text-haze sm:text-sm">{s.label}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-3 text-sm text-haze">
            Every forecast made only from earlier races. The pole-sitter won {pct(headline.winner_accuracy.pole_sitter, 0)}.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <a
              href={GITHUB_URL}
              className={`${buttonBase} bg-sodium text-asphalt hover:bg-sodium/85`}
            >
              View the code on GitHub
            </a>
            <a
              href={REPORT_URL}
              className={`${buttonBase} border border-kerb text-chalk hover:border-haze`}
            >
              Read the full report
            </a>
            {DASHBOARD_URL ? (
              <a
                href={DASHBOARD_URL}
                className={`${buttonBase} border border-kerb text-chalk hover:border-haze`}
              >
                Open the live dashboard
              </a>
            ) : null}
          </div>
        </div>
      </div>
      <p className="relative mx-auto max-w-6xl px-5 pb-6 text-right text-xs text-haze sm:px-8 md:absolute md:inset-x-0 md:bottom-0">
        Airflow is an illustration of ideal flow around a generic car, not CFD. Drag to turn the car.
      </p>
    </header>
  );
}
