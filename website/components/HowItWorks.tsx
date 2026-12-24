import Section from "./Section";

const steps = [
  {
    name: "Data",
    text: "Official results, qualifying, lap times and pit stops from Jolpica, and tyre stints from OpenF1. Practice and telemetry come from FastF1 when imported.",
  },
  {
    name: "Features",
    text: "Grid, qualifying gap, recent form of driver and team using prior races only, reliability and record at the circuit, with team names joined across renames.",
  },
  {
    name: "Race model",
    text: "A Plackett-Luce finish-order model, a linear and a gradient-boosted version blended, refitted before every race and weighted towards recent races.",
  },
  {
    name: "Calibration",
    text: "Fitted on earlier out-of-sample races only: a temperature for the win, and a lightly shrunk beta-calibration map for the places behind it.",
  },
  {
    name: "Season",
    text: "A Monte Carlo of the remaining races and sprints, with countback tie-breaks and title status.",
  },
  {
    name: "Strategy",
    text: "A lap-by-lap Monte Carlo that compares pit plans on common random numbers, using tyre pace and wear measured from earlier races, with a recommendation, confidence and sensitivity checks.",
  },
];

export default function HowItWorks() {
  return (
    <Section
      id="how"
      title="How it works"
      kicker="Six steps from raw results to a forecast. Ideas that did not improve the model when tested the same way are left out."
    >
      <ol className="grid gap-x-[var(--gap-columns)] gap-y-[var(--space-xl)] sm:grid-cols-2 lg:grid-cols-3">
        {steps.map((s, i) => (
          <li key={s.name} className="border-t border-rule pt-[var(--space-md)]">
            <p className="figure text-2xl text-muted" aria-hidden="true">{i + 1}</p>
            <h3 className="mt-1 text-xl text-ink">{s.name}</h3>
            <p className="mt-2 max-w-[44ch] text-base leading-relaxed text-muted">{s.text}</p>
          </li>
        ))}
      </ol>
    </Section>
  );
}
