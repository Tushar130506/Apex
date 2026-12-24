"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import type { Compound } from "./three/f1car";

const CarScene = dynamic(() => import("./three/CarScene"), { ssr: false });

const COMPOUNDS: { id: Compound; label: string; note: string }[] = [
  { id: "soft", label: "Soft", note: "Fastest over one lap, wears quickest." },
  { id: "medium", label: "Medium", note: "The usual middle stint." },
  { id: "hard", label: "Hard", note: "Slowest over one lap, lasts longest." },
];

/** The car on a studio floor, wearing the compound the visitor picks. */
export default function CarStage() {
  const [compound, setCompound] = useState<Compound>("medium");
  const current = COMPOUNDS.find((c) => c.id === compound)!;
  return (
    <figure className="m-0 mb-[var(--space-2xl)]">
      <div className="stage relative aspect-[16/9] w-full overflow-hidden rounded-[var(--radius-card)] max-sm:aspect-[4/3]">
        <CarScene compound={compound} />
      </div>
      <figcaption className="mt-[var(--space-md)] flex flex-wrap items-center gap-x-[var(--space-lg)] gap-y-[var(--space-sm)]">
        <span role="group" aria-label="Tyre compound" className="inline-flex border border-rule">
          {COMPOUNDS.map((c) => (
            <button
              key={c.id}
              type="button"
              aria-pressed={compound === c.id}
              onClick={() => setCompound(c.id)}
              className="inline-flex min-h-11 items-center gap-2 px-[var(--space-md)] text-sm text-muted transition-colors duration-[var(--dur-short)] hover:text-ink aria-pressed:bg-paper-3 aria-pressed:text-ink"
            >
              <span aria-hidden="true" className="h-2.5 w-2.5 rounded-full" style={{ background: `var(--color-${c.id})` }} />
              {c.label}
            </button>
          ))}
        </span>
        <span className="text-sm text-muted">
          {current.note} A generic car, no team livery. Drag to turn it.
        </span>
      </figcaption>
    </figure>
  );
}
