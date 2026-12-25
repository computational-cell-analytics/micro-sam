"""The plots of the N/C ratio of the Platynereis time-lapse with 2.5 min interval, over time and on the lineage.

The plots use the saved results of 'analyze_huisken_nc_ratio_2p5min.py' and the lineage of the tracked nuclei.
Only the cells that the analysis keeps are used. The lineage plots are the ones of the 3-6 hpf time-lapse
('plot_huisken_lineage_ratio.py'):

- 'nc_ratio.png': the median and the quartiles of the N/C ratio at each time point, and the number of cells. This is
  the plot of 'analyze_huisken_nc_ratio_2p5min.py', from 'nc_ratio_summary.tsv' and 'cell_counts.tsv'.
- 'lineage_tree.png': one tree per root track over time. Each track is colored by the N/C ratio of its cell at each
  time point, gray where there is no ratio (the cells that are left out, e.g. around each division).
- 'lineage_cycles.png': the N/C ratio over the cell cycle of each track that is born and divides, normalized to 0 at
  the birth and 1 at the division. The color is the generation: the depth in the lineage tree, i.e. the number of
  divisions since the first time point (not since the zygote). Cycles shorter than --min_cycle_length time points
  are left out, because they are mostly false divisions. The panels:
  - top row: one panel per generation, the cycles and their median.
  - bottom row: the median of each generation with at least MIN_OVERLAY_CYCLES cycles, and the N/C ratio, the cell
    volume and the nucleus volume in the middle of each cycle, with each parent connected to its daughters. The
    spiral cleavage is unequal, so the cells of one generation differ much in size. The effect of a division shows
    in the comparison of a daughter with its parent, not in the pooled cells of each generation.

The plots are saved in --plot_dir, by default the folder 'plots' next to --result_dir.

Usage:
    python plot_huisken_lineage_nc_ratio_2p5min.py  # the results in OUTPUT_DIR/nc_ratio
    python plot_huisken_lineage_nc_ratio_2p5min.py --result_dir ../results/platynereis-tracking/nc_ratio \\
        --tracks ../results/platynereis-tracking/nuclei_tracks_fixed.h5  # a copy of the results
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patheffects

import analyze_huisken_nc_ratio_2p5min as analysis
from plot_huisken_lineage_ratio import (
    MID_CYCLE, MIN_MID_VALUES, N_PHASE_BINS, MIN_BIN_VALUES, TEXT_COLOR, add_generations, get_cycles, plot_tree,
)

RATIO_LABEL = "N/C ratio (nucleus / cytoplasm volume)"
FIRST_TIMEPOINT, INTERVAL_MIN = analysis.base.TIMEPOINTS[0], analysis.base.INTERVAL_MIN
# An ordinal one-hue ramp for generation 1, 2, ..., in another hue than the blue N/C ratio of the lineage tree.
GENERATION_COLORS = ("#f0965a", "#e2763c", "#cc5c25", "#ab481b", "#883915", "#662b10", "#481e0b")
MIN_OVERLAY_CYCLES = 3
RING = [patheffects.Stroke(linewidth=4.5, foreground="white"), patheffects.Normal()]


def to_minutes(t):
    return t * INTERVAL_MIN


def load_data(result_dir, tracks_path):
    """Load the kept cells of the cell table, with the column names of the 3-6 hpf plots, and the lineage."""
    table_path = os.path.join(result_dir, os.path.basename(analysis.CELL_TABLE_PATH))
    table = analysis.load_cell_table(table_path)
    if "outlier" not in table.columns:
        raise ValueError(f"{table_path} has no outlier column, run the analysis again.")
    lineage = add_generations(analysis.load_lineage(tracks_path).drop(columns="divides"))
    table = table[table["outlier"] == ""].rename(columns={"track_id": "nucleus_id", "nc_ratio": "ratio"})
    unknown = set(table["nucleus_id"]) - set(lineage.index)
    if unknown:
        raise ValueError(f"{len(unknown)} tracks of {table_path} are not in the lineage of {tracks_path}.")
    return table, lineage


def generation_color(generation):
    return GENERATION_COLORS[generation - 1]


def binned_median(cells, bins):
    """The median N/C ratio in each phase bin, NaN for the bins with too few values."""
    binned = cells.groupby(pd.cut(cells["phase"], bins, include_lowest=True), observed=False)["ratio"]
    return binned.median().where(binned.size() >= MIN_BIN_VALUES).to_numpy()


def draw_mid_cycle(ax, cycles, mid, x, column, label):
    """The mid-cycle value of each cycle over its generation, with each parent connected to its daughters."""
    parents = cycles.loc[mid.index, "parent_id"]
    pairs = parents[parents.isin(mid.index)]
    for track_id, parent_id in pairs.items():
        ax.plot(
            [x[parent_id], x[track_id]], [mid.at[parent_id, column], mid.at[track_id, column]],
            color=generation_color(cycles.at[track_id, "generation"]), linewidth=1, zorder=1,
        )
    colors = [generation_color(generation) for generation in cycles.loc[mid.index, "generation"]]
    ax.scatter(x[mid.index], mid[column], s=28, color=colors, edgecolors="white", linewidths=1, zorder=2)
    factor = mid.loc[pairs.index, column].to_numpy() / mid.loc[pairs.to_numpy(), column].to_numpy()
    ax.set_title(
        f"{label}, mid-cycle\ndaughter / parent: x{np.median(factor):.2f}, "
        f"higher in {np.mean(factor > 1):.0%} of {len(factor)} pairs", fontsize=9,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Generation")


def plot_cycles(table, lineage, min_cycle_length, path):
    """Plot the N/C ratio and the volumes over the cell cycle, colored by generation."""
    cycles, cells = get_cycles(table, lineage, min_cycle_length)
    generations = sorted(cycles["generation"].unique())
    if generations[-1] > len(GENERATION_COLORS):
        raise ValueError(f"There are {generations[-1]} generations, but only {len(GENERATION_COLORS)} colors.")
    bins = np.linspace(0, 1, N_PHASE_BINS + 1)
    centers = (bins[:-1] + bins[1:]) / 2

    fig = plt.figure(figsize=(3 * len(generations), 8), layout="constrained")
    grid = fig.add_gridspec(2, 1)
    top = grid[0].subgridspec(1, len(generations)).subplots(sharey=True)
    bottom = grid[1].subgridspec(1, 4).subplots()
    ratio_axes = [*top, bottom[0], bottom[1]]
    for ax in ratio_axes[1:]:
        ax.sharey(ratio_axes[0])
    bottom[3].sharey(bottom[2])

    for ax, generation in zip(top, generations):
        color = generation_color(generation)
        gen_cells = cells[cells["generation"] == generation]
        for _, track in gen_cells.groupby("nucleus_id"):
            ax.plot(
                track["phase"], track["ratio"], color=color, alpha=0.45, linewidth=0.8, marker="o", markersize=2
            )
        ax.plot(centers, binned_median(gen_cells, bins), color=color, linewidth=2.5, path_effects=RING)
        n_cycles = (cycles["generation"] == generation).sum()
        ax.set_title(f"Generation {generation} ({n_cycles} cycles)", fontsize=9)
        ax.set_xlabel("Cell cycle (birth to division)")
        ax.set_xlim(0, 1)
    top[0].set_yscale("log")
    top[0].set_ylabel(RATIO_LABEL)

    ax = bottom[0]
    for generation in generations:
        if (cycles["generation"] == generation).sum() >= MIN_OVERLAY_CYCLES:
            median = binned_median(cells[cells["generation"] == generation], bins)
            ax.plot(centers, median, color=generation_color(generation), linewidth=2, label=f"generation {generation}")
    ax.set_title(f"Median per generation (>= {MIN_OVERLAY_CYCLES} cycles)", fontsize=9)
    ax.set_xlabel("Cell cycle (birth to division)")
    ax.set_xlim(0, 1)
    ax.set_ylabel(RATIO_LABEL)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_COLOR)

    mid = cells[cells["phase"].between(*MID_CYCLE)].groupby("nucleus_id")
    mid = mid[["ratio", "cell_volume", "nucleus_volume"]].median()[mid.size() >= MIN_MID_VALUES]
    x = cycles["generation"] + np.random.default_rng(0).uniform(-0.15, 0.15, len(cycles))
    draw_mid_cycle(bottom[1], cycles, mid, x, "ratio", "N/C ratio")
    draw_mid_cycle(bottom[2], cycles, mid, x, "cell_volume", "Cell volume")
    draw_mid_cycle(bottom[3], cycles, mid, x, "nucleus_volume", "Nucleus volume")
    bottom[2].set_ylabel("Volume (voxels)")
    for ax in bottom[1:]:
        ax.set_xticks(generations)

    for ax in [*top, *bottom]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"N/C ratio over the cell cycle (2.5 min time-lapse); generation: number of divisions since "
        f"TL{FIRST_TIMEPOINT}", fontsize=10,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved the plot to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--result_dir", default=analysis.RESULT_DIR,
        help="The folder with the tables of the analysis."
    )
    parser.add_argument("--plot_dir", help="The folder for the plots, by default 'plots' next to --result_dir.")
    parser.add_argument("--tracks", default=analysis.TRACKS_PATH, help="The tracked nuclei with the lineage.")
    parser.add_argument(
        "--min_cycle_length", type=int, default=10, help="The minimal number of time points of a cell cycle."
    )
    args = parser.parse_args()
    plot_dir = args.plot_dir or os.path.join(os.path.dirname(os.path.abspath(args.result_dir)), "plots")
    os.makedirs(plot_dir, exist_ok=True)

    summary = pd.read_csv(os.path.join(args.result_dir, "nc_ratio_summary.tsv"), sep="\t")
    counts = pd.read_csv(os.path.join(args.result_dir, "cell_counts.tsv"), sep="\t")
    analysis.plot_ratio(summary, counts, os.path.join(plot_dir, "nc_ratio.png"))

    table, lineage = load_data(args.result_dir, args.tracks)
    plot_tree(
        table, lineage, None, os.path.join(plot_dir, "lineage_tree.png"),
        to_time=to_minutes, step=INTERVAL_MIN, shaded_timepoints=(),
        time_label=f"Time (min after TL{FIRST_TIMEPOINT})", ratio_label=RATIO_LABEL,
        title="N/C ratio on the lineage (2.5 min time-lapse); gray: no ratio",
    )
    plot_cycles(table, lineage, args.min_cycle_length, os.path.join(plot_dir, "lineage_cycles.png"))


if __name__ == "__main__":
    main()
