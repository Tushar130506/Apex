import Section from "./Section";

const limits = [
  "The top pick only matches the pole-sitter; the gain is in the probabilities.",
  "There is no practice pace for races after the committed feature table (it needs an F1TV account), no pre-race weather forecasts and no live timing feed.",
  "The strategy simulator models one car: no traffic, rivals' stops, safety-car timing or position-dependent stop cost. It never predicts three or more stops, its stop-count lead over simple rules is not established, and its compound choice is no better than always hard.",
  "Fuel mass is estimated, not measured.",
  "The aero module is experimental: it has no CFD results yet and its lap-time estimate uses a generic car.",
];

export default function Limitations() {
  return (
    <Section id="limits" title="What it does not do" kicker="Known limits, stated plainly.">
      <ul className="grid max-w-3xl gap-3">
        {limits.map((l) => (
          <li key={l} className="rounded-[var(--radius-card)] border border-rule bg-paper-2 p-4 leading-relaxed text-ink">
            {l}
          </li>
        ))}
      </ul>
    </Section>
  );
}
