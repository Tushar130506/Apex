import { headline } from "@/lib/data";
import { interval, pct, points, signed } from "@/lib/format";
import Section from "./Section";
import StatCard from "./StatCard";
import VerdictBadge from "./VerdictBadge";

const fixed3 = (x: number) => x.toFixed(3);

export default function HeadlineResults() {
  const { log_loss, winner_accuracy, championship } = headline;
  const seasons = championship.seasons;
  return (
    <Section
      id="results"
      title="Headline results"
      kicker={`Tested on ${headline.races} races from ${headline.first_season} to ${headline.last_season}. Each forecast used only races before it.`}
    >
      <div className="grid gap-x-[var(--gap-columns)] gap-y-[var(--space-2xl)] md:grid-cols-2">
        <StatCard
          title="Winner log loss"
          figure={fixed3(log_loss.model)}
          comparison={
            <>
              Against {fixed3(log_loss.grid_only)} from grid position alone.
              Lower is better: it rewards confident correct probabilities and
              punishes confident wrong ones.
            </>
          }
          detail={`Difference ${signed(log_loss.difference.mean)}, ${interval(log_loss.difference, signed)}`}
          verdict={<VerdictBadge difference={log_loss.difference} />}
        />
        <StatCard
          title="Winner accuracy"
          figure={pct(winner_accuracy.model)}
          comparison={
            <>
              The model&apos;s top pick won {pct(winner_accuracy.model)} of
              races, against {pct(winner_accuracy.pole_sitter)} for simply
              picking the pole-sitter.
            </>
          }
          detail={`Difference ${points(winner_accuracy.difference.mean)}, ${interval(winner_accuracy.difference, points)}`}
          verdict={<VerdictBadge difference={winner_accuracy.difference} />}
        />
        <StatCard
          title="Winner in the top three"
          figure={pct(headline.winner_in_top_three)}
          comparison="The race winner was among the model's three most likely winners."
        />
        <StatCard
          title="Championship favourite"
          figure={pct(championship.champion_was_favourite)}
          comparison={`The eventual champion was the model's favourite at ${pct(championship.champion_was_favourite)} of ${championship.checkpoints} checkpoints across ${seasons[0]} to ${seasons[seasons.length - 1]}. ${seasons.length} seasons is a small sample, and one had a dominant champion.`}
        />
      </div>
      <p className="mt-[var(--space-2xl)] max-w-[52ch] font-display text-[length:var(--text-title)] leading-snug text-ink">
        The pole-sitter wins more than half of F1 races, so the model&apos;s
        value is in calibrated probabilities for every driver, not in beating
        pole on the top pick.
      </p>
    </Section>
  );
}
