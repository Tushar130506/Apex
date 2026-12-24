import type { SectionId } from "./Section";
import { GITHUB_URL } from "@/lib/links";

export const NAV_ITEMS: { id: SectionId; label: string }[] = [
  { id: "results", label: "Results" },
  { id: "races", label: "Every race" },
  { id: "calibration", label: "Calibration" },
  { id: "example", label: "Example" },
  { id: "championship", label: "Title odds" },
  { id: "laps", label: "Replay" },
  { id: "tracks", label: "Tracks" },
  { id: "strategy", label: "Strategy" },
  { id: "checks", label: "Checks" },
  { id: "how", label: "Method" },
  { id: "limits", label: "Limits" },
];

/** Sticky top bar; on narrow screens the links scroll sideways inside it. */
export default function Nav() {
  return (
    <>
    <a
      href="#main"
      className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[60] focus:rounded focus:bg-accent focus:px-3 focus:py-2 focus:text-accent-ink"
    >
      Skip to content
    </a>
    <nav
      aria-label="Sections"
      className="sticky top-0 z-[300] border-b border-rule bg-paper/90 backdrop-blur"
    >
      <div className="container flex h-16 items-center gap-[var(--space-lg)]">
        <a
          href="#top"
          aria-label="APEX, back to the top"
          className="shrink-0 font-display text-2xl text-ink"
        >
          APEX
        </a>
        <ul className="no-scrollbar nav-fade flex min-w-0 flex-1 gap-1 overflow-x-auto">
          {NAV_ITEMS.map((item) => (
            <li key={item.id} className="shrink-0">
              <a
                href={`#${item.id}`}
                className="block px-2 py-2 text-sm text-muted transition-colors duration-[var(--dur-short)] hover:text-ink"
              >
                {item.label}
              </a>
            </li>
          ))}
        </ul>
        <a
          href={GITHUB_URL}
          className="hidden shrink-0 text-sm font-semibold text-ink underline decoration-rule-strong underline-offset-[0.3em] transition-colors duration-[var(--dur-short)] hover:decoration-ink sm:block"
        >
          Code on GitHub
        </a>
      </div>
    </nav>
    </>
  );
}
