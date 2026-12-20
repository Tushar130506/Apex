import { fit } from "@/lib/data";
import { interval, signed } from "@/lib/format";
import FitChart from "./FitChart";
import Section from "./Section";

/** The published settings are the variant whose difference from itself is exactly zero. */
const isPublished = ({ minus_published: d }: { minus_published: { mean: number; low: number; high: number } }) =>
  d.mean === 0 && d.low === 0 && d.high === 0;

/**
 * Direction-aware verdict for this table only: a positive difference from the
 * published settings means the variant's log loss is higher, i.e. worse.
 */
function Direction({ difference }: { difference: { low: number; high: number } }) {
  const worse = difference.low > 0;
  const better = difference.high < 0;
  const text = worse ? "Worse (established)" : better ? "Better (established)" : "No clear difference";
  const style = worse
    ? "border-sodium bg-sodium/10 text-sodium"
    : better
      ? "border-verdict-yes bg-verdict-yes/15 text-verdict-yes"
      : "border-haze bg-chalk/5 text-chalk";
  return (
    <span className={"inline-flex items-center rounded-full border px-2.5 py-0.5 text-sm font-semibold " + style}>
      {text}
    </span>
  );
}

export default function ChecksSection() {
  const bars = fit.variants.map((v, i) => ({
    label: String(i + 1),
    name: v.variant,
    in_sample: v.in_sample,
    out_of_sample: v.out_of_sample,
    published: isPublished(v),
  }));
  return (
    <Section
      id="checks"
      title="Is the published model the best one?"
      kicker="Other settings were tried against the published ones. Judged on how well each predicts the next race, not on how well it fits past races. Lower log loss is better."
    >
      <p className="mb-8 max-w-3xl text-lg leading-relaxed text-chalk">
        No variant is measurably better than the published settings. A model
        that fits the past more closely can still predict the next race worse,
        so the out-of-sample bars are the ones that count.
      </p>
      <p className="mb-8 max-w-3xl text-haze">
        This check was run after the settings were fixed, as a test of them,
        and on the same races. The losses shown are before calibration.
      </p>
      <FitChart bars={bars} />
      <div className="mt-8 overflow-x-auto rounded-lg border border-kerb">
        <table className="w-full min-w-[44rem] text-left text-sm">
          <caption className="bg-asphalt-raised px-4 py-3 text-left font-medium text-chalk">
            Log loss by variant, and its difference from the published settings
          </caption>
          <thead className="text-haze">
            <tr className="border-t border-kerb">
              <th scope="col" className="px-4 py-2 font-medium">#</th>
              <th scope="col" className="px-4 py-2 font-medium">Variant</th>
              <th scope="col" className="px-4 py-2 text-right font-medium">In-sample</th>
              <th scope="col" className="px-4 py-2 text-right font-medium">Out-of-sample</th>
              <th scope="col" className="px-4 py-2 font-medium">Minus published</th>
              <th scope="col" className="px-4 py-2 font-medium">
                Verdict
                <span className="block text-xs font-normal">Positive = worse than published</span>
              </th>
            </tr>
          </thead>
          <tbody className="text-chalk">
            {fit.variants.map((v, i) => {
              const published = bars[i].published;
              return (
                <tr key={v.variant} className={"border-t border-kerb" + (published ? " bg-asphalt-raised" : "")}>
                  <td className="px-4 py-3 tabular-nums text-haze">{i + 1}</td>
                  <th scope="row" className="px-4 py-3 font-normal">
                    {v.variant}
                    {published ? (
                      <span className="ml-2 rounded-full border border-sodium px-2 py-0.5 text-xs font-semibold text-sodium">
                        Published
                      </span>
                    ) : null}
                  </th>
                  <td className="px-4 py-3 text-right tabular-nums">{v.in_sample.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right tabular-nums">{v.out_of_sample.toFixed(3)}</td>
                  <td className="px-4 py-3 tabular-nums">
                    {published ? (
                      <span className="text-haze">–</span>
                    ) : (
                      <>
                        <span className="block">{signed(v.minus_published.mean)}</span>
                        <span className="block text-xs text-haze">{interval(v.minus_published, signed)}</span>
                      </>
                    )}
                  </td>
                  <td className="px-4 py-3">
                    {published ? <span className="text-haze">–</span> : <Direction difference={v.minus_published} />}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Section>
  );
}
