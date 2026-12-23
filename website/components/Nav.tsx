import type { SectionId } from "./Section";
import { GITHUB_URL } from "@/lib/links";

export const NAV_ITEMS: { id: SectionId; label: string }[] = [
  { id: "results", label: "Results" },
  { id: "races", label: "Every race" },
  { id: "calibration", label: "Calibration" },
  { id: "example", label: "Example race" },
  { id: "championship", label: "Championship" },
  { id: "laps", label: "Replay" },
  { id: "tracks", label: "Tracks" },
  { id: "strategy", label: "Strategy" },
  { id: "checks", label: "Model checks" },
  { id: "how", label: "How it works" },
  { id: "limits", label: "Limitations" },
];

/** Sticky top bar; on narrow screens the links scroll sideways inside it. */
export default function Nav() {
  return (
    <>
    <a
      href="#main"
      className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[60] focus:rounded focus:bg-sodium focus:px-3 focus:py-2 focus:text-asphalt"
    >
      Skip to content
    </a>
    <nav
      aria-label="Sections"
      className="sticky top-0 z-50 border-b border-kerb bg-asphalt/90 backdrop-blur"
    >
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-4 px-5 sm:px-8">
        <a
          href="#top"
          className="shrink-0 font-display text-lg font-extrabold tracking-wide text-chalk"
        >
          APEX
        </a>
        <ul className="no-scrollbar nav-fade flex min-w-0 flex-1 gap-1 overflow-x-auto">
          {NAV_ITEMS.map((item) => (
            <li key={item.id} className="shrink-0">
              <a
                href={`#${item.id}`}
                className="block rounded px-2.5 py-1.5 text-sm text-haze transition-colors hover:text-chalk"
              >
                {item.label}
              </a>
            </li>
          ))}
        </ul>
        <a
          href={GITHUB_URL}
          className="hidden shrink-0 text-sm font-medium text-sodium hover:underline sm:block"
        >
          GitHub
        </a>
      </div>
    </nav>
    </>
  );
}
