#!/usr/bin/env python
"""Draw the README figures from committed results.

  python scripts/make_figures.py

Writes docs/figures/calibration.png (win and podium reliability from
runs/race_order_walk_forward/metrics.json) and, when
runs/strategy_validation/summary.json exists, docs/figures/strategy_validation.png.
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


if __name__ == "__main__":
    main()
