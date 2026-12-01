"""
Plot alns_cpsat_ablation.csv (from benchmark_cpsat_repair.py).

Left:  gap to BKS (%) per instance -- bar = mean over seeds, dots = seeds.
Right: iterations run per variant (log scale) -- what each variant could
       afford, explaining why equal-time no-CP-SAT still loses.

    uv run python alns_src/plot_cpsat_ablation.py
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
_p = argparse.ArgumentParser()
_p.add_argument("--csv", type=Path, default=HERE / "alns_cpsat_ablation.csv")
_p.add_argument("--out", type=Path, default=HERE / "cpsat_ablation.png")
_p.add_argument("--note", default="", help="extra text for the footnote (e.g. run settings)")
_p.add_argument("--cp-desc", default="0.5 s, 6 workers per call", help="CP-SAT repair settings for the footnote")
_a = _p.parse_args()
CSV, OUT = _a.csv, _a.out

VARIANTS = [
    ("cpsat", "ALNS + CP-SAT repair (300 it)", "#257de0"),
    ("no_cpsat_it", "ALNS, no CP-SAT, same iterations", "#f47230"),
    ("no_cpsat_t", "ALNS, no CP-SAT, same wall time", "#00b894"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

rows = list(csv.DictReader(CSV.open()))
_tf = float(rows[0].get("time_factor") or 1)
# Actual time ratio (differs from time_factor if the CP-SAT columns were re-run).
_ratio = sum(float(r["no_cpsat_t_secs"]) for r in rows) / sum(float(r["cpsat_secs"]) for r in rows)
if abs(_ratio - _tf) > 0.3 * _tf:
    _tf_desc = f"~{_ratio:.1f}x"
    _time_note = f"Time runs get ~{_ratio:.1f}x the CP-SAT run's search time (overall)."
else:
    _tf_desc = f"{_tf:g}x"
    _time_note = (f"Time runs get {_tf:g}x the CP-SAT run's search time." if _tf != 1
                  else "Same-time runs get the CP-SAT run's search time.")
if _tf_desc != "1x":
    VARIANTS[2] = ("no_cpsat_t", f"ALNS, no CP-SAT, {_tf_desc} CP-SAT's time", VARIANTS[2][2])
# Iteration counts come from the CSV (the CP-SAT columns may have been re-run with more iterations).
_cp_it, _nocp_it = int(rows[0]["cpsat_iters"]), int(rows[0]["no_cpsat_it_iters"])
VARIANTS[0] = ("cpsat", f"ALNS + CP-SAT repair ({_cp_it} it)", VARIANTS[0][2])
if _cp_it != _nocp_it:
    VARIANTS[1] = ("no_cpsat_it", f"ALNS, no CP-SAT, {_nocp_it} it", VARIANTS[1][2])
instances = list(dict.fromkeys(r["instance"] for r in rows))


def values(inst: str, col: str) -> np.ndarray:
    return np.array([float(r[col]) for r in rows if r["instance"] == inst])


plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})

x = np.arange(len(instances))
w = 0.26
for ax, col_suffix, ylabel in ((ax1, "gap_pct", "Gap to best known solution (%)"),
                               (ax2, "iters", "ALNS iterations (log scale)")):
    for k, (key, label, color) in enumerate(VARIANTS):
        xs = x + (k - 1) * w
        means = [values(i, f"{key}_{col_suffix}").mean() for i in instances]
        if ax is ax1:
            ax.bar(xs, means, width=w - 0.03, color=color, label=label, zorder=2)
        else:  # bars on a log axis exaggerate; use a mean marker instead
            ax.scatter(xs, means, s=70, marker="D", color=color, edgecolor="white",
                       linewidth=1.5, label=label, zorder=3)
        for xi, inst, m in zip(xs, instances, means):
            v = values(inst, f"{key}_{col_suffix}")
            ax.scatter(np.full(len(v), xi), v, s=14, color="white", edgecolor=TEXT,
                       linewidth=0.8, zorder=4)
            if ax is ax1:  # label above the highest of mean / seeds so dots never cover it
                ax.text(xi, max(m, v.max()) + 0.5, f"{m:.1f}", ha="center", va="bottom",
                        fontsize=8, color=TEXT)
    ax.set_xticks(x, instances)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)

ax2.set_yscale("log")
ax2.set_xlim(-0.6, len(instances) - 0.4)
ax1.set_title("Solution quality (lower is better)", loc="left", fontsize=11)
ax2.set_title("Search effort", loc="left", fontsize=11)
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, -0.06, "Bars: mean of 3 seeds; dots: individual seeds. " + f"CP-SAT repair: {_a.cp_desc}. " +
         _time_note + (f"\n{_a.note}" if _a.note else ""), ha="center", fontsize=8.5, color=TEXT2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
print(f"Saved {OUT}")
