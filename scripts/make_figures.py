#!/usr/bin/env python
"""Draw the README figures from committed results.

  python scripts/make_figures.py

Writes docs/figures/calibration.png (win and podium reliability from
runs/race_order_walk_forward/metrics.json) and, when
runs/strategy_validation/summary.json exists, docs/figures/strategy_validation.png;
docs/figures/fit_diagnostics.png from runs/fit_diagnostics/race_model.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


# Reference palette (light surface): two categorical slots, text and grid inks.
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230"]


def _pyplot():
    """matplotlib, imported only when drawing (pip install -e ".[figures]")."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def calibration(metrics: dict, out: Path) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=160, facecolor=SURFACE)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.80, 0.86, "perfect calibration", color=TEXT_2, fontsize=8.5, rotation=38, ha="center")
    for (key, name), color in zip((("win_reliability", "Win"), ("podium_reliability", "Podium")), SERIES):
        rows = [row for row in metrics.get(key, []) if row["rows"] >= 20]
        x = [row["predicted"] for row in rows]
        y = [row["observed"] for row in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=name)
        ax.annotate(name, (x[-1], y[-1]), xytext=(6, -4), textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Predicted probability", color=TEXT, fontsize=10)
    ax.set_ylabel("Observed frequency", color=TEXT, fontsize=10)
    races = metrics.get("overall", {}).get("races")
    ax.set_title(f"Calibration, walk-forward over {races} races (2021-2026)", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def strategy(summary: dict, out: Path) -> None:
    plt = _pyplot()
    test = summary["test"]
    stops = test["stop_count_accuracy"]
    rows = [
        ("Simulator, tuned on 2024", stops["simulator_tuned"], SERIES[0]),
        ("Always one stop", stops["always_one_stop"], TEXT_2),
        ("Repeat last year at this circuit", stops["last_year_same_circuit"], TEXT_2),
        ("Simulator, untuned", stops["simulator_untuned"], TEXT_2),
    ][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=160, facecolor=SURFACE)
    _style(ax)
    ax.grid(False, axis="y")
    labels = [name for name, _, _ in rows]
    values = [100 * item["mean"] for _, item, _ in rows]
    lows = [100 * (item["mean"] - item["ci95_low"]) for _, item, _ in rows]
    highs = [100 * (item["ci95_high"] - item["mean"]) for _, item, _ in rows]
    ax.barh(labels, values, color=[color for _, _, color in rows], height=0.55)
    ax.errorbar(values, labels, xerr=[lows, highs], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    for value, label in zip(values, labels):
        ax.text(2, label, f"{value:.0f}%", va="center", ha="left", color=SURFACE, fontsize=9, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Drivers whose number of pit stops was predicted (95% interval)", color=TEXT, fontsize=9)
    ax.tick_params(axis="y", labelcolor=TEXT, labelsize=9, length=0)
    ax.set_title(f"Pit-stop count, {stops['simulator_tuned']['races']} dry races 2025-2026 (held out)", color=TEXT,
                 fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


FIT_ORDER = [
    ("linear only, l2 30 (simpler)", "Linear, strong regularisation"),
    ("blend, 40 tree rounds (simpler)", "Blend, 40 tree rounds"),
    ("linear only, l2 3", "Linear only"),
    ("linear only, l2 0.3 (less regularised)", "Linear, weak regularisation"),
    ("blend, half-life 20 races", "Blend, half-life 20 races"),
    ("published (blend, l2 3, 5-leaf trees, 120 rounds, half-life 60 races)", "Published blend"),
    ("blend, no forgetting", "Blend, old races not down-weighted"),
    ("published blend + neural network (one third)", "Blend + neural net (1/3)"),
    ("trees only", "Trees only"),
    ("neural network only, 8 hidden units, l2 3", "Neural net, 8 units"),
    ("blend, last 40 races only", "Blend, last 40 races only"),
    ("blend, 15-leaf trees, 400 rounds, l2 1 (more complex)", "Blend, large trees"),
    ("neural network only, 32 hidden units, l2 0.3 (more complex)", "Neural net, 32 units"),
]


def fitting(table, out: Path, limit: float = 1.45) -> None:
    """In-sample against out-of-sample winner log loss per model variant."""
    plt = _pyplot()
    rows = table.set_index("variant")
    entries = [(label, rows.loc[name]) for name, label in FIT_ORDER if name in rows.index][::-1]
    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=160, facecolor=SURFACE)
    _style(ax)
    ax.grid(False, axis="y")
    published = rows.loc[next(name for name, label in FIT_ORDER if label == "Published blend"), "out_of_sample_log_loss"]
    ax.axvline(published, color=GRID, linewidth=6, zorder=0)
    for y, (label, row) in enumerate(entries):
        inside, outside = row["in_sample_log_loss"], row["out_of_sample_log_loss"]
        ax.plot([min(inside, limit), min(outside, limit)], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.scatter(min(inside, limit), y, s=46, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=2,
                   label="Races trained on" if y == 0 else None)
        ax.scatter(min(outside, limit), y, s=46, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   label="Next race (unseen)" if y == 0 else None)
        if outside > limit:
            ax.annotate(f"{outside:.2f} \u2192", (limit, y), xytext=(-4, 7), textcoords="offset points",
                        ha="right", color=TEXT_2, fontsize=8)
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([label for label, _ in entries])
    ax.tick_params(axis="y", labelcolor=TEXT, labelsize=9, length=0)
    ax.set_xlim(0, limit + 0.02)
    ax.set_xlabel("Winner log loss before calibration (lower is better)", color=TEXT, fontsize=9)
    ax.set_title("Fit check: simpler at top, more complex at bottom", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=8.5, loc="lower left", ncol=2,
              bbox_to_anchor=(-0.02, -0.25))
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(Path("runs/race_order_walk_forward/metrics.json").read_text(encoding="utf-8"))
    calibration(metrics, out / "calibration.png")
    print(f"wrote {out / 'calibration.png'}")
    summary_path = Path("runs/strategy_validation/summary.json")
    if summary_path.exists():
        strategy(json.loads(summary_path.read_text(encoding="utf-8")), out / "strategy_validation.png")
        print(f"wrote {out / 'strategy_validation.png'}")
    fit_path = Path("runs/fit_diagnostics/race_model.csv")
    if fit_path.exists():
        import pandas as pd

        fitting(pd.read_csv(fit_path), out / "fit_diagnostics.png")
        print(f"wrote {out / 'fit_diagnostics.png'}")


if __name__ == "__main__":
    main()
