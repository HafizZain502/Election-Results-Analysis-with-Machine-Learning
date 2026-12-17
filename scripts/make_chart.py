"""Draw the README chart from results/metrics.json (run evaluate.py first)."""
import json
from pathlib import Path

from chart_style import render

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "metrics.json").read_text())["leave_one_district_out"]["by_counted_share"]
labels = [b["counted"] for b in r["running_dhondt"]]
x = list(range(len(labels)))


def draw(ax, c):
    series = (("model_leave_one_district_out", c["neutral"], "random forest,\nunseen district"),
              ("running_dhondt", c["accent"], "running D'Hondt\nallocation in the feed"))
    for key, colour, name in series:
        y = [b["mae_seats"] for b in r[key]]
        ax.plot(x, y, color=colour, lw=2, marker="o", ms=8, markeredgecolor=c["surface"], markeredgewidth=1.5)
        ax.text(x[0] + 0.12, y[0], name, ha="left", va="center", fontsize=11, color=c["ink"])
    ax.set_xticks(x, labels)
    ax.set_xlabel("Share of parishes counted in the district")
    ax.set_ylabel("Mean error (seats per party)")
    ax.set_ylim(0, 0.3)
    ax.grid(axis="x", visible=False)


render(draw, "seat-error", ROOT / "assets",
       title="The live D'Hondt count beat the model",
       subtitle="Portugal 2019, 20 districts, 20,509 party snapshots; lower is better")
