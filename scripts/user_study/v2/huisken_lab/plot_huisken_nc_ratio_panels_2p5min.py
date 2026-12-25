"""The paper panels of the N/C ratio on the lineage of the Platynereis time-lapse with 2.5 min interval.

The panels use the same cells and complete cell cycles as 'plot_huisken_lineage_nc_ratio_2p5min.py':

- 'nc_ratio_cell_cycle': the N/C ratio from birth to division, pooled across lineages. Thin lines are the cycles.
  The bold line and the band are the median and the quartiles over the cycles, so each cycle has the same weight.
- 'nc_ratio_mother_daughter': the mid-cycle N/C ratio of each daughter over the one of its mother. The color is the
  cell cycle depth of the daughter: the number of divisions since the start of the movie (not since the zygote).
  Only daughters that also divide in the movie have a complete cycle and thus a point.

The panels are not pooled by depth: only large cells with a low N/C ratio divide often enough to reach a high depth,
so the median per depth falls although the N/C ratio rises from mother to daughter.

Each panel is saved as svg and png, and both together as 'nc_ratio_panels'.

Usage:
    python plot_huisken_nc_ratio_panels_2p5min.py --output_dir <DIR>
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

from plot_huisken_lineage_nc_ratio_2p5min import load_data
from plot_huisken_lineage_ratio import MID_CYCLE, MIN_MID_VALUES, N_PHASE_BINS, get_cycles

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT, "..", "..", "..", "plotting", "v2", "for_paper"))
from plot_style import METHOD_COLORS, TEXT_COLOR, set_style  # noqa: E402

RESULT_ROOT = os.path.join(ROOT, "..", "results", "platynereis-tracking")
COLOR = METHOD_COLORS["micro-sam2"]
CYCLE_COLOR = "#b2cbd5"
REFERENCE_COLOR = "#6b6b6b"
DEPTH_COLORS = {2: "#f0965a", 3: "#cc5c25", 4: "#883915", 5: "#3d1808"}
MAX_DEPTH = max(DEPTH_COLORS)  # Deeper cycles are pooled with this depth.
PANEL_SIZE = (1.593, 1.15)  # Inch, the axes size of the other plots of the figure.
MARGINS = (0.45, 0.75, 0.35, 0.2)  # Inch: left, right, bottom, top.


def cycle_profiles(cells):
    """The median N/C ratio of each cycle (rows) in each phase bin (columns), NaN for bins without a kept cell."""
    bins = np.linspace(0, 1, N_PHASE_BINS + 1)
    phase_bin = pd.cut(cells["phase"], bins, include_lowest=True, labels=(bins[:-1] + bins[1:]) / 2).astype(float)
    return cells.groupby(["nucleus_id", phase_bin])["ratio"].median().unstack()


def mother_daughter_pairs(cycles, cells):
    """The mid-cycle N/C ratio of each daughter and its mother, for the pairs where both have a complete cycle."""
    mid = cells[cells["phase"].between(*MID_CYCLE)].groupby("nucleus_id")["ratio"]
    mid = mid.median()[mid.size() >= MIN_MID_VALUES]
    pairs = cycles.loc[mid.index, ["parent_id", "generation"]].rename(columns={"generation": "depth"})
    pairs = pairs[pairs["parent_id"].isin(mid.index)]
    return pairs.assign(daughter=mid[pairs.index], mother=mid[pairs["parent_id"]].to_numpy())


def set_log_ticks(axis, ticks):
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())
    axis.set_ticks(ticks)


def plot_cell_cycle(ax, cells):
    for _, track in cells.groupby("nucleus_id"):
        ax.plot(track["phase"], track["ratio"], color=CYCLE_COLOR, linewidth=0.3, zorder=1)
    profiles = cycle_profiles(cells)
    lower, median, upper = (profiles.quantile(q) for q in (0.25, 0.5, 0.75))
    ax.fill_between(profiles.columns, lower, upper, color=COLOR, alpha=0.3, lw=0, zorder=2, label="Quartiles")
    ax.plot(profiles.columns, median, color=COLOR, linewidth=1.2, zorder=3, label="Median")
    ax.plot([], [], color=CYCLE_COLOR, linewidth=0.6, label="Single cycle")
    ax.set_yscale("log")
    set_log_ticks(ax.yaxis, [0.01, 0.1, 1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cell cycle (birth to division)")
    ax.set_ylabel("N/C volume ratio")
    ax.set_title(f"Pooled across lineages ($\\it{{n}}$ = {len(profiles)} cell cycles)", fontweight="normal", fontsize=6)
    add_legend(ax)
    print(
        f"Cell cycle: {len(profiles)} cycles, median {median.iloc[0]:.2f} (first bin) to {median.iloc[-1]:.2f} (last)"
    )


def plot_mother_daughter(ax, pairs):
    limits = (0.018, 1.2)
    ax.plot(limits, limits, color=REFERENCE_COLOR, linewidth=0.6, linestyle="--", zorder=1)
    depths = pairs["depth"].clip(upper=MAX_DEPTH)
    for depth, color in DEPTH_COLORS.items():
        group = pairs[depths == depth]
        name = f"≥{depth}" if depth == MAX_DEPTH else f"{depth}"
        ax.scatter(
            group["mother"], group["daughter"], s=11, color=color, edgecolors="white", linewidths=0.3, zorder=2,
            label=f"{name} ({len(group)})",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    for axis in (ax.xaxis, ax.yaxis):
        set_log_ticks(axis, [0.03, 0.1, 0.3, 1])
    ax.set_xlabel("N/C ratio, mother")
    ax.set_ylabel("N/C ratio, daughter")
    factor = pairs["daughter"] / pairs["mother"]
    ax.set_title(f"Daughter / mother: median ×{factor.median():.2f}", fontweight="normal", fontsize=6)
    add_legend(ax, "Cell cycle\ndepth ($\\it{n}$)")
    print(f"Mother-daughter: {len(factor)} daughters of {pairs['parent_id'].nunique()} mothers, "
          f"median factor {factor.median():.2f}, higher in {(factor > 1).mean():.0%}")


def add_legend(ax, title=None):
    ax.legend(
        title=title, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=6, title_fontsize=6,
        labelcolor=TEXT_COLOR, handlelength=1.2, handletextpad=0.5, borderaxespad=0.3,
    )


def make_figure(n_panels):
    """A figure with panels of the fixed axes size next to each other."""
    left, right, bottom, top = MARGINS
    slot, height = left + PANEL_SIZE[0] + right, bottom + PANEL_SIZE[1] + top
    fig = plt.figure(figsize=(n_panels * slot, height))
    axes = [
        fig.add_axes((
            (i * slot + left) / (n_panels * slot), bottom / height,
            PANEL_SIZE[0] / (n_panels * slot), PANEL_SIZE[1] / height,
        )) for i in range(n_panels)
    ]
    return fig, axes


def save(fig, output_dir, name):
    for extension in ("svg", "png"):
        fig.savefig(os.path.join(output_dir, f"{name}.{extension}"), dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result_dir", default=os.path.join(RESULT_ROOT, "nc_ratio"), help="The analysis tables.")
    parser.add_argument(
        "--tracks", default=os.path.join(RESULT_ROOT, "nuclei_tracks_fixed.h5"),
        help="The tracked nuclei with the lineage."
    )
    parser.add_argument("--output_dir", default=os.path.join(RESULT_ROOT, "plots"), help="The folder for the panels.")
    parser.add_argument(
        "--min_cycle_length", type=int, default=10, help="The minimal number of time points of a cell cycle."
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_style()

    table, lineage = load_data(args.result_dir, args.tracks)
    cycles, cells = get_cycles(table, lineage, args.min_cycle_length)
    panels = {
        "nc_ratio_cell_cycle": lambda ax: plot_cell_cycle(ax, cells),
        "nc_ratio_mother_daughter": lambda ax: plot_mother_daughter(ax, mother_daughter_pairs(cycles, cells)),
    }
    for name, plot in panels.items():
        fig, (ax,) = make_figure(1)
        plot(ax)
        save(fig, args.output_dir, name)
    fig, axes = make_figure(len(panels))
    for ax, plot in zip(axes, panels.values()):
        plot(ax)
    save(fig, args.output_dir, "nc_ratio_panels")


if __name__ == "__main__":
    main()
