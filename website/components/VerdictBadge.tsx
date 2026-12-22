import type { Interval } from "@/lib/data";
import { verdict } from "@/lib/format";

/**
 * Plain-words verdict on a comparison. Both states are the same size and
 * equally readable; "Not established" is never dimmed or hidden.
 */
export default function VerdictBadge({ difference }: { difference: Interval }) {
  const text = verdict(difference);
  const yes = difference.established;
  return (
    <span
      className={
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-sm font-semibold " +
        (yes
          ? "border-verdict-yes bg-verdict-yes/15 text-verdict-yes"
          : "border-haze bg-chalk/5 text-chalk")
      }
    >
      <svg aria-hidden="true" viewBox="0 0 12 12" className="h-3 w-3">
        {yes ? (
          <path d="M2 6.5 5 9l5-6" fill="none" stroke="currentColor" strokeWidth="2" />
        ) : (
          <path d="M2.5 6h7" fill="none" stroke="currentColor" strokeWidth="2" />
        )}
      </svg>
      {text}
    </span>
  );
}
