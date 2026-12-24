import { DASHBOARD_URL, GITHUB_URL, REPORT_URL } from "@/lib/links";

const SOURCES = [
  { name: "Jolpica", href: "https://github.com/jolpica/jolpica-f1" },
  { name: "OpenF1", href: "https://openf1.org" },
  { name: "FastF1", href: "https://github.com/theOehrly/Fast-F1" },
];

export default function Footer() {
  return (
    <footer className="bg-paper-deep">
      <div className="container grid gap-[var(--space-xl)] py-[var(--space-3xl)] text-base text-muted md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <p className="font-display text-[length:var(--text-section)] leading-none text-ink">APEX</p>
          <p className="mt-2 leading-relaxed">
            An independent project. Not affiliated with Formula 1, the FIA or
            any team.
          </p>
        </div>
        <div>
          <h2 className="font-body text-base font-semibold text-ink">Links</h2>
          <ul className="mt-2 space-y-1.5">
            <li>
              <a href={GITHUB_URL} className="hover:text-ink hover:underline">
                Code on GitHub
              </a>
            </li>
            <li>
              <a href={REPORT_URL} className="hover:text-ink hover:underline">
                Full race model report
              </a>
            </li>
            {DASHBOARD_URL ? (
              <li>
                <a href={DASHBOARD_URL} className="hover:text-ink hover:underline">
                  Live dashboard
                </a>
              </li>
            ) : null}
          </ul>
        </div>
        <div>
          <h2 className="font-body text-base font-semibold text-ink">Data</h2>
          <p className="mt-2 leading-relaxed">
            Results and timing data from{" "}
            {SOURCES.map((s, i) => (
              <span key={s.name}>
                <a href={s.href} className="text-ink hover:underline">
                  {s.name}
                </a>
                {i < SOURCES.length - 2 ? ", " : i === SOURCES.length - 2 ? " and " : "."}
              </span>
            ))}
          </p>
        </div>
      </div>
    </footer>
  );
}
