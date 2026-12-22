import { DASHBOARD_URL, GITHUB_URL, REPORT_URL } from "@/lib/links";

const SOURCES = [
  { name: "Jolpica", href: "https://github.com/jolpica/jolpica-f1" },
  { name: "OpenF1", href: "https://openf1.org" },
  { name: "FastF1", href: "https://github.com/theOehrly/Fast-F1" },
];

export default function Footer() {
  return (
    <footer className="border-t border-kerb bg-asphalt-raised">
      <div className="mx-auto grid max-w-6xl gap-8 px-5 py-12 text-sm text-haze sm:px-8 md:grid-cols-3">
        <div>
          <p className="font-display text-lg font-extrabold text-chalk">APEX</p>
          <p className="mt-2 leading-relaxed">
            An independent project. Not affiliated with Formula 1, the FIA or
            any team.
          </p>
        </div>
        <div>
          <h2 className="font-medium text-chalk">Links</h2>
          <ul className="mt-2 space-y-1.5">
            <li>
              <a href={GITHUB_URL} className="hover:text-chalk hover:underline">
                Code on GitHub
              </a>
            </li>
            <li>
              <a href={REPORT_URL} className="hover:text-chalk hover:underline">
                Full race model report
              </a>
            </li>
            {DASHBOARD_URL ? (
              <li>
                <a href={DASHBOARD_URL} className="hover:text-chalk hover:underline">
                  Live dashboard
                </a>
              </li>
            ) : null}
          </ul>
        </div>
        <div>
          <h2 className="font-medium text-chalk">Data</h2>
          <p className="mt-2 leading-relaxed">
            Results and timing data from{" "}
            {SOURCES.map((s, i) => (
              <span key={s.name}>
                <a href={s.href} className="text-chalk hover:underline">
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
